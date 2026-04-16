"""
Medical Knowledge Graph integration for diagnosis-to-finding inference.

Knowledge sources (in priority order):
  1. Curated mappings  — always available, highest confidence, radiology-specific
  2. HPO (Human Phenotype Ontology) via ontology.jax.org/api
       - No API key, no registration, completely open
       - 16,000+ phenotype terms with disease→phenotype annotations
       - Gold standard for clinical phenotype-to-disease mapping
  3. Monarch Initiative via api.monarchinitiative.org
       - No API key, no registration, completely open
       - Aggregates HPO, OMIM, Orphanet, ClinVar into one unified graph
       - Richer than SNOMED for phenotype associations

Both APIs are free, open, and designed for programmatic bulk access.
Responses are cached locally so each diagnosis is only queried once.

UMLS/SNOMED-CT and BioPortal/RadLex are retained as optional sources
for users who have those keys, but are no longer required.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import os

try:
    import requests
    HAS_REQUESTS = True
except ImportError:
    HAS_REQUESTS = False

from .diagnosis_finding_mappings import (
    DIAGNOSIS_TO_FINDINGS,
    CURATED_DIAGNOSIS_TO_FINDINGS,
    CURATED_FINDINGS,
    FINDING_TO_INDEX,
    TARGET_FINDINGS,
    DIAGNOSIS_SNOMED_CODES,
    normalize_diagnosis_name,
)

logger = logging.getLogger(__name__)

# ── HPO disease search terms for each diagnosis ────────────────────────────────
# Maps our internal diagnosis labels to search terms that work well in HPO/Monarch.
# These are used when querying the open APIs.
_DIAGNOSIS_SEARCH_TERMS: Dict[str, List[str]] = {
    "pneumonia":          ["pneumonia", "lung infection"],
    "tuberculosis":       ["tuberculosis", "pulmonary tuberculosis"],
    "covid19":            ["COVID-19", "SARS-CoV-2"],
    "lung_cancer":        ["lung carcinoma", "lung cancer", "pulmonary neoplasm"],
    "adenocarcinoma":     ["lung adenocarcinoma"],
    "squamous_cell_carcinoma": ["squamous cell carcinoma of lung"],
    "small_cell_lung_cancer":  ["small cell lung carcinoma"],
    "pulmonary_fibrosis": ["pulmonary fibrosis", "idiopathic pulmonary fibrosis"],
    "copd":               ["chronic obstructive pulmonary disease", "COPD"],
    "emphysema":          ["pulmonary emphysema"],
    "bronchiectasis":     ["bronchiectasis"],
    "pleural_effusion":   ["pleural effusion"],
    "pulmonary_embolism": ["pulmonary embolism"],
    "sarcoidosis":        ["sarcoidosis", "pulmonary sarcoidosis"],
    "aortic_aneurysm":    ["aortic aneurysm", "thoracic aortic aneurysm"],
    "small_airway_disease": ["small airway disease", "bronchiolitis", "air trapping"],
    "inflammatory_process": ["pneumonia", "lung inflammation", "pulmonary inflammation"],
    "normal":             [],  # no phenotype associations for normal
}

# HPO terms that map to our internal finding vocabulary
# Used to translate HPO phenotype labels → our snake_case finding names
_HPO_FINDING_MAP: Dict[str, str] = {
    "pulmonary nodule":                  "nodule",
    "lung nodule":                       "nodule",
    "solitary pulmonary nodule":         "nodule",
    "pulmonary mass":                    "mass",
    "lung mass":                         "mass",
    "ground-glass opacity":              "ground_glass_opacity",
    "ground glass opacity":              "ground_glass_opacity",
    "pulmonary ground-glass opacity":    "ground_glass_opacity",
    "pulmonary consolidation":           "consolidation",
    "lung consolidation":                "consolidation",
    "pleural effusion":                  "pleural_effusion",
    "lymphadenopathy":                   "lymphadenopathy",
    "mediastinal lymphadenopathy":       "lymphadenopathy",
    "hilar lymphadenopathy":             "lymphadenopathy",
    "pulmonary cavitation":              "cavitation",
    "cavitation":                        "cavitation",
    "pulmonary calcification":           "calcification",
    "calcification":                     "calcification",
    "atelectasis":                       "atelectasis",
    "pulmonary atelectasis":             "atelectasis",
    "bronchiectasis":                    "bronchiectasis",
    "pulmonary emphysema":               "emphysema",
    "emphysema":                         "emphysema",
    "pulmonary fibrosis":                "fibrosis",
    "lung fibrosis":                     "fibrosis",
    "honeycombing":                      "honeycombing",
    "pulmonary honeycombing":            "honeycombing",
    "tree-in-bud pattern":               "tree_in_bud",
    "tree in bud":                       "tree_in_bud",
    "air bronchogram":                   "air_bronchogram",
    "pneumothorax":                      "pneumothorax",
    "cardiomegaly":                      "cardiomegaly",
    "pericardial effusion":              "pericardial_effusion",
    "pulmonary embolism":                "pulmonary_embolism",
    "interlobular septal thickening":    "interlobular_septal_thickening",
    "septal thickening":                 "interlobular_septal_thickening",
    "centrilobular nodules":             "centrilobular_nodules",
    "peribronchial thickening":          "peribronchial_thickening",
    "mosaic attenuation":                "mosaic_attenuation",
    "air trapping":                      "air_trapping",
    "mediastinal mass":                  "mediastinal_mass",
    "hilar enlargement":                 "hilar_enlargement",
    "pleural thickening":                "pleural_thickening",
    "rib fracture":                      "rib_fracture",
    "vertebral lesion":                  "spine_lesion",
    "aortic aneurysm":                   "aortic_aneurysm",
}

# Confidence weights for HPO/Monarch relationship types
_MONARCH_RELATION_WEIGHTS: Dict[str, float] = {
    "biolink:has_phenotype":             0.90,
    "biolink:associated_with":           0.75,
    "biolink:contributes_to":            0.65,
    "biolink:causes":                    0.80,
    "biolink:manifestation_of":          0.85,
}


class MedicalKnowledgeGraph:
    """
    Query medical knowledge graphs to infer findings from diagnoses.

    Primary sources (no API key required):
      - HPO (Human Phenotype Ontology) via ontology.jax.org/api
      - Monarch Initiative via api.monarchinitiative.org

    Optional sources (API key required, kept for backward compatibility):
      - UMLS/SNOMED-CT (umls_api_key)
      - BioPortal/RadLex (bioportal_api_key)

    All responses are cached locally. Each diagnosis is queried at most once.
    """

    def __init__(
        self,
        cache_path: Optional[str] = None,
        umls_api_key: Optional[str] = None,
        bioportal_api_key: Optional[str] = None,
        use_online_apis: bool = False,
    ):
        """
        Args:
            cache_path:         Path to cache API responses (strongly recommended)
            umls_api_key:       Optional UMLS key for SNOMED-CT (not required)
            bioportal_api_key:  Optional BioPortal key for RadLex (not required)
            use_online_apis:    Enable online API queries (HPO + Monarch always used
                                when True; SNOMED/RadLex only if keys are provided)
        """
        self.cache_path = Path(cache_path) if cache_path else None
        self.umls_api_key = umls_api_key or os.getenv("UMLS_API_KEY")
        self.bioportal_api_key = bioportal_api_key or os.getenv("BIOPORTAL_API_KEY")
        self.use_online_apis = use_online_apis and HAS_REQUESTS

        self.cache: Dict[str, Any] = {}
        if self.cache_path and self.cache_path.exists():
            self._load_cache()

        self.target_findings = TARGET_FINDINGS
        self.finding_to_index = FINDING_TO_INDEX

        sources = ["curated"]
        if self.use_online_apis:
            sources += ["HPO (ontology.jax.org)", "Monarch (api.monarchinitiative.org)"]
            if self.umls_api_key:
                sources.append("SNOMED-CT (UMLS)")
            if self.bioportal_api_key:
                sources.append("RadLex (BioPortal)")

        logger.info(f"MedicalKnowledgeGraph initialized — sources: {', '.join(sources)}")

    # ── Cache helpers ──────────────────────────────────────────────────────────

    def _load_cache(self) -> None:
        try:
            with open(self.cache_path, "r") as f:
                self.cache = json.load(f)
            logger.info(f"Loaded {len(self.cache)} cached KG entries")
        except Exception as e:
            logger.warning(f"Failed to load KG cache: {e}")
            self.cache = {}

    def _save_cache(self) -> None:
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, "w") as f:
                    json.dump(self.cache, f, indent=2)
            except Exception as e:
                logger.warning(f"Failed to save KG cache: {e}")

    def _get(self, url: str, params: dict = None, timeout: int = 15) -> Optional[dict]:
        """HTTP GET with retry and rate-limit handling."""
        for attempt in range(3):
            try:
                resp = requests.get(url, params=params, timeout=timeout,
                                    headers={"Accept": "application/json"})
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    wait = 2 ** attempt
                    logger.debug(f"Rate limited by {url}, waiting {wait}s")
                    time.sleep(wait)
                    continue
                logger.debug(f"HTTP {resp.status_code} from {url}")
                return None
            except Exception as e:
                logger.debug(f"Request failed ({url}): {e}")
                if attempt < 2:
                    time.sleep(1)
        return None

    # ── Public API ─────────────────────────────────────────────────────────────

    def get_findings_for_diagnosis(
        self,
        diagnosis: str,
        include_uncertain: bool = True,
    ) -> Dict[str, float]:
        """
        Get findings for a diagnosis, limited to the known TARGET_FINDINGS vocabulary.
        Used by the legacy SoftLabelGenerator path.
        """
        diagnosis_normalized = normalize_diagnosis_name(diagnosis)
        finding_scores: Dict[str, float] = {f: 0.0 for f in self.target_findings}

        # Curated baseline
        if diagnosis_normalized in DIAGNOSIS_TO_FINDINGS:
            for finding, score in DIAGNOSIS_TO_FINDINGS[diagnosis_normalized].items():
                if finding in finding_scores:
                    finding_scores[finding] = max(finding_scores[finding], score)

        if self.use_online_apis:
            for finding, score in self._query_hpo(diagnosis_normalized).items():
                if finding in finding_scores and finding_scores[finding] == 0:
                    finding_scores[finding] = score * 0.85

            for finding, score in self._query_monarch(diagnosis_normalized).items():
                if finding in finding_scores and finding_scores[finding] == 0:
                    finding_scores[finding] = score * 0.80

        if not include_uncertain:
            finding_scores = {f: s for f, s in finding_scores.items() if s >= 0.3}

        return finding_scores

    def get_findings_for_diagnosis_dynamic(
        self,
        diagnosis: str,
    ) -> Dict[str, float]:
        """
        Get ALL findings for a diagnosis — not limited to any hardcoded vocabulary.
        Used by DataRegistry to dynamically build the complete findings vocabulary.

        Sources merged in priority order:
          1. Curated mappings (highest confidence, radiology-specific)
          2. HPO (free, no key)
          3. Monarch Initiative (free, no key)
          4. SNOMED-CT via UMLS (optional, if key provided)
          5. RadLex via BioPortal (optional, if key provided)
        """
        diagnosis_normalized = normalize_diagnosis_name(diagnosis)
        result: Dict[str, float] = {}

        # 1. Curated
        if diagnosis_normalized in CURATED_DIAGNOSIS_TO_FINDINGS:
            for finding, score in CURATED_DIAGNOSIS_TO_FINDINGS[diagnosis_normalized].items():
                result[finding] = max(result.get(finding, 0), score)

        if not self.use_online_apis:
            return result

        # 2. HPO
        for finding, score in self._query_hpo_dynamic(diagnosis_normalized).items():
            result[finding] = max(result.get(finding, 0), score * 0.85)

        # 3. Monarch
        for finding, score in self._query_monarch_dynamic(diagnosis_normalized).items():
            result[finding] = max(result.get(finding, 0), score * 0.80)

        # 4. SNOMED-CT (optional)
        if self.umls_api_key:
            for finding, score in self._query_snomed_dynamic(diagnosis_normalized).items():
                result[finding] = max(result.get(finding, 0), score * 0.75)

        # 5. RadLex (optional)
        if self.bioportal_api_key:
            for finding, score in self._query_radlex_dynamic(diagnosis_normalized).items():
                result[finding] = max(result.get(finding, 0), score * 0.70)

        return result

    # ── HPO queries (free, no key) ─────────────────────────────────────────────

    def _query_hpo(self, diagnosis: str) -> Dict[str, float]:
        """Query HPO for findings, mapped to TARGET_FINDINGS vocabulary."""
        raw = self._query_hpo_dynamic(diagnosis)
        return {f: s for f, s in raw.items() if f in self.finding_to_index}

    def _query_hpo_dynamic(self, diagnosis: str) -> Dict[str, float]:
        """
        Query HPO (ontology.jax.org/api) for all phenotype terms associated
        with a diagnosis. Returns snake_case finding names → confidence scores.

        No API key required. Rate limit: ~10 req/s (we cache aggressively).
        """
        cache_key = f"hpo_dynamic_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        result: Dict[str, float] = {}
        
        # Get search terms: use curated list if available, otherwise generate automatically
        if diagnosis in _DIAGNOSIS_SEARCH_TERMS:
            search_terms = _DIAGNOSIS_SEARCH_TERMS[diagnosis]
        else:
            # Automatic fallback: generate multiple search variations
            base_term = diagnosis.replace("_", " ")
            search_terms = [
                base_term,  # e.g., "aortic aneurysm"
                f"pulmonary {base_term}",  # e.g., "pulmonary aortic aneurysm"
                f"{base_term} disease",  # e.g., "aortic aneurysm disease"
            ]
            logger.debug(f"Auto-generated search terms for '{diagnosis}': {search_terms}")

        for term in search_terms:
            # Step 1: search for the disease term in HPO
            search_data = self._get(
                "https://ontology.jax.org/api/hp/search",
                params={"q": term, "category": "disease", "max": 5},
            )
            if not search_data:
                continue

            for disease in search_data.get("diseases", []):
                disease_id = disease.get("diseaseId", "")
                if not disease_id:
                    continue

                # Step 2: get phenotype annotations for this disease
                annot_data = self._get(
                    f"https://ontology.jax.org/api/network/annotation/{disease_id}",
                )
                if not annot_data:
                    continue

                for assoc in annot_data.get("associations", []):
                    hpo_label = assoc.get("ontologyTerm", {}).get("name", "").lower()
                    frequency = assoc.get("frequency", {}).get("label", "")

                    # Map HPO label to our finding vocabulary
                    finding = self._map_hpo_label(hpo_label)
                    if finding:
                        score = self._hpo_frequency_to_score(frequency)
                        result[finding] = max(result.get(finding, 0), score)

            time.sleep(0.1)  # be polite to the free API

        self.cache[cache_key] = result
        self._save_cache()
        logger.debug(f"HPO: {diagnosis} → {len(result)} findings")
        return result

    def _map_hpo_label(self, label: str) -> Optional[str]:
        """Map an HPO phenotype label to our internal finding name."""
        label = label.lower().strip()

        # Direct lookup in our map
        if label in _HPO_FINDING_MAP:
            return _HPO_FINDING_MAP[label]

        # Fuzzy: check if any known HPO term is a substring
        for hpo_term, finding in _HPO_FINDING_MAP.items():
            if hpo_term in label or label in hpo_term:
                return finding

        # Normalize to snake_case and return as novel finding
        return self._normalize_finding_name(label)

    @staticmethod
    def _hpo_frequency_to_score(frequency_label: str) -> float:
        """Convert HPO frequency annotation to a confidence score."""
        freq_map = {
            "obligate":       1.00,   # 100%
            "very frequent":  0.90,   # 80-99%
            "frequent":       0.75,   # 30-79%
            "occasional":     0.50,   # 5-29%
            "very rare":      0.25,   # 1-4%
            "excluded":       0.00,
        }
        label = frequency_label.lower().strip()
        for key, score in freq_map.items():
            if key in label:
                return score
        return 0.60  # default when frequency not specified

    # ── Monarch Initiative queries (free, no key) ──────────────────────────────

    def _query_monarch(self, diagnosis: str) -> Dict[str, float]:
        """Query Monarch for findings, mapped to TARGET_FINDINGS vocabulary."""
        raw = self._query_monarch_dynamic(diagnosis)
        return {f: s for f, s in raw.items() if f in self.finding_to_index}

    def _query_monarch_dynamic(self, diagnosis: str) -> Dict[str, float]:
        """
        Query Monarch Initiative API (api.monarchinitiative.org) for all
        phenotype associations for a diagnosis.

        No API key required. Aggregates HPO, OMIM, Orphanet, ClinVar.
        """
        cache_key = f"monarch_dynamic_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        result: Dict[str, float] = {}
        
        # Get search terms: use curated list if available, otherwise generate automatically
        if diagnosis in _DIAGNOSIS_SEARCH_TERMS:
            search_terms = _DIAGNOSIS_SEARCH_TERMS[diagnosis]
        else:
            # Automatic fallback: generate multiple search variations
            base_term = diagnosis.replace("_", " ")
            search_terms = [
                base_term,
                f"pulmonary {base_term}",
                f"{base_term} disease",
            ]
            logger.debug(f"Auto-generated search terms for '{diagnosis}': {search_terms}")

        for term in search_terms:
            # Step 1: search for disease entity
            search_data = self._get(
                "https://api.monarchinitiative.org/v3/api/search",
                params={"q": term, "category": "biolink:Disease", "limit": 5},
            )
            if not search_data:
                continue

            for item in search_data.get("items", []):
                disease_id = item.get("id", "")
                if not disease_id:
                    continue

                # Step 2: get phenotype associations
                assoc_data = self._get(
                    f"https://api.monarchinitiative.org/v3/api/entity/{disease_id}/phenotypes",
                    params={"limit": 100},
                )
                if not assoc_data:
                    continue

                for assoc in assoc_data.get("items", []):
                    phenotype = assoc.get("object", {})
                    label = phenotype.get("label", "").lower()
                    predicate = assoc.get("predicate", "biolink:has_phenotype")

                    finding = self._map_hpo_label(label)
                    if finding:
                        weight = _MONARCH_RELATION_WEIGHTS.get(predicate, 0.70)
                        result[finding] = max(result.get(finding, 0), weight)

            time.sleep(0.1)

        self.cache[cache_key] = result
        self._save_cache()
        logger.debug(f"Monarch: {diagnosis} → {len(result)} findings")
        return result

    # ── SNOMED-CT via UMLS (optional, kept for backward compatibility) ─────────

    def _query_snomed_dynamic(self, diagnosis: str) -> Dict[str, float]:
        """Query SNOMED-CT via UMLS REST API (requires umls_api_key)."""
        if not self.umls_api_key:
            return {}

        cache_key = f"snomed_dynamic_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        result: Dict[str, float] = {}
        diagnosis_codes = DIAGNOSIS_SNOMED_CODES.get(diagnosis, [])

        if not diagnosis_codes:
            diagnosis_codes = self._search_snomed_code(diagnosis)

        for code in diagnosis_codes:
            data = self._get(
                f"https://uts-ws.nlm.nih.gov/rest/content/current/source/SNOMEDCT_US/{code}/relations",
                params={"apiKey": self.umls_api_key},
            )
            if not data:
                continue

            for rel in data.get("result", []):
                rel_type = rel.get("additionalRelationLabel", "")
                target_name = rel.get("relatedIdName", "").lower()

                if rel_type in ["has_finding", "associated_with", "may_cause",
                                "finding_site", "clinical_finding"]:
                    finding_name = self._normalize_finding_name(target_name)
                    if finding_name:
                        weight = {
                            "has_finding": 0.9, "associated_with": 0.7,
                            "may_cause": 0.6, "finding_site": 0.5,
                            "clinical_finding": 0.8,
                        }.get(rel_type, 0.5)
                        result[finding_name] = max(result.get(finding_name, 0), weight)

        self.cache[cache_key] = result
        self._save_cache()
        return result

    def _search_snomed_code(self, diagnosis: str) -> List[str]:
        """Search SNOMED-CT for a diagnosis code by name."""
        if not self.umls_api_key:
            return []

        cache_key = f"snomed_search_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        codes: List[str] = []
        data = self._get(
            "https://uts-ws.nlm.nih.gov/rest/search/current",
            params={
                "apiKey": self.umls_api_key,
                "string": diagnosis.replace("_", " "),
                "sabs": "SNOMEDCT_US",
                "returnIdType": "code",
                "pageSize": 5,
            },
        )
        if data:
            for item in data.get("result", {}).get("results", []):
                ui = item.get("ui", "")
                if ui and ui != "NONE":
                    codes.append(ui)

        self.cache[cache_key] = codes
        self._save_cache()
        return codes

    # ── RadLex via BioPortal (optional, kept for backward compatibility) ───────

    def _query_radlex_dynamic(self, diagnosis: str) -> Dict[str, float]:
        """Query RadLex via BioPortal SPARQL (requires bioportal_api_key)."""
        if not self.bioportal_api_key:
            return {}

        cache_key = f"radlex_dynamic_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        result: Dict[str, float] = {}
        query = f"""
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?finding ?label WHERE {{
            ?disease rdfs:label ?diseaseLabel .
            FILTER(CONTAINS(LCASE(?diseaseLabel), "{diagnosis.replace('_', ' ')}"))
            ?disease <http://radlex.org/has_imaging_finding> ?finding .
            ?finding rdfs:label ?label .
        }}
        LIMIT 50
        """
        try:
            resp = requests.post(
                "http://sparql.bioontology.org/sparql",
                data={"query": query},
                headers={
                    "Accept": "application/json",
                    "Authorization": f"apikey token={self.bioportal_api_key}",
                },
                timeout=15,
            )
            if resp.status_code == 200:
                for binding in resp.json().get("results", {}).get("bindings", []):
                    label = binding.get("label", {}).get("value", "").lower()
                    finding_name = self._normalize_finding_name(label)
                    if finding_name:
                        result[finding_name] = max(result.get(finding_name, 0), 0.80)
        except Exception as e:
            logger.debug(f"RadLex query failed for {diagnosis}: {e}")

        self.cache[cache_key] = result
        self._save_cache()
        return result

    # ── Utilities ──────────────────────────────────────────────────────────────

    def get_all_diagnosis_mappings(self) -> Dict[str, Dict[str, float]]:
        return DIAGNOSIS_TO_FINDINGS.copy()

    def validate_diagnosis(self, diagnosis: str) -> bool:
        return normalize_diagnosis_name(diagnosis) in DIAGNOSIS_TO_FINDINGS

    def suggest_similar_diagnosis(self, diagnosis: str) -> Optional[str]:
        normalized = normalize_diagnosis_name(diagnosis)
        for known in DIAGNOSIS_TO_FINDINGS.keys():
            if normalized in known or known in normalized:
                return known
        return None

    @staticmethod
    def _normalize_finding_name(raw_name: str) -> Optional[str]:
        """Convert a raw phenotype label to a clean snake_case finding name."""
        if not raw_name:
            return None

        # Remove parenthetical qualifiers e.g. "(disorder)", "(finding)"
        name = re.sub(r'\s*\([^)]*\)\s*', ' ', raw_name).strip()

        # Remove trailing "of (the) lung/chest/thorax/body" phrases
        name = re.sub(
            r'\s+of\s+(the\s+)?(lung|chest|thorax|body).*$',
            '',
            name,
            flags=re.IGNORECASE,
        )

        # Normalize to snake_case
        name = name.lower().strip()
        name = re.sub(r'[^a-z0-9\s]', '', name)
        name = re.sub(r'\s+', '_', name)

        if not name or len(name) < 3:
            return None

        return name
