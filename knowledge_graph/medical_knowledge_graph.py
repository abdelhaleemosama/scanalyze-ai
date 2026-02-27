"""
Medical Knowledge Graph integration for diagnosis-to-finding inference.
Supports SNOMED-CT, RadLex queries and curated mappings.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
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
    FINDING_SNOMED_CODES,
    DIAGNOSIS_SNOMED_CODES,
    normalize_diagnosis_name,
)

logger = logging.getLogger(__name__)


class MedicalKnowledgeGraph:
    """
    Query medical knowledge graphs to infer findings from diagnoses.
    
    Supports:
    - Curated mappings (high confidence, always available)
    - SNOMED-CT queries via UMLS API (requires API key)
    - RadLex queries via BioPortal (requires API key)
    
    Falls back to curated mappings if APIs unavailable.
    """
    
    def __init__(
        self,
        cache_path: Optional[str] = None,
        umls_api_key: Optional[str] = None,
        bioportal_api_key: Optional[str] = None,
        use_online_apis: bool = False,
    ):
        """
        Initialize the knowledge graph.
        
        Args:
            cache_path: Path to cache API responses
            umls_api_key: UMLS API key (get from https://uts.nlm.nih.gov/)
            bioportal_api_key: BioPortal API key (get from https://bioportal.bioontology.org/)
            use_online_apis: Whether to query online APIs (default: False, use curated only)
        """
        self.cache_path = Path(cache_path) if cache_path else None
        self.umls_api_key = umls_api_key or os.getenv("UMLS_API_KEY")
        self.bioportal_api_key = bioportal_api_key or os.getenv("BIOPORTAL_API_KEY")
        self.use_online_apis = use_online_apis and HAS_REQUESTS
        
        self.cache: Dict[str, Any] = {}
        if self.cache_path and self.cache_path.exists():
            self._load_cache()
        
        # Reference to our target findings
        self.target_findings = TARGET_FINDINGS
        self.finding_to_index = FINDING_TO_INDEX
        
        logger.info(f"MedicalKnowledgeGraph initialized (online_apis={self.use_online_apis})")
    
    def _load_cache(self) -> None:
        """Load cached API responses."""
        try:
            with open(self.cache_path, 'r') as f:
                self.cache = json.load(f)
            logger.info(f"Loaded {len(self.cache)} cached entries")
        except Exception as e:
            logger.warning(f"Failed to load cache: {e}")
            self.cache = {}
    
    def _save_cache(self) -> None:
        """Save API responses to cache."""
        if self.cache_path:
            try:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.cache_path, 'w') as f:
                    json.dump(self.cache, f, indent=2)
            except Exception as e:
                logger.warning(f"Failed to save cache: {e}")
    
    def get_findings_for_diagnosis(
        self,
        diagnosis: str,
        include_uncertain: bool = True,
    ) -> Dict[str, float]:
        """
        Get findings associated with a diagnosis with confidence scores.
        
        Combines multiple knowledge sources:
        1. Curated mappings (highest priority)
        2. SNOMED-CT relationships (if API available)
        3. RadLex imaging findings (if API available)
        
        Args:
            diagnosis: Diagnosis name
            include_uncertain: Include low-confidence findings
            
        Returns:
            Dictionary mapping finding names to confidence scores [0, 1]
        """
        # Normalize diagnosis name
        diagnosis_normalized = normalize_diagnosis_name(diagnosis)
        
        # Initialize all findings to 0
        finding_scores: Dict[str, float] = {f: 0.0 for f in self.target_findings}
        
        # Source 1: Curated mappings (always use these as baseline)
        if diagnosis_normalized in DIAGNOSIS_TO_FINDINGS:
            curated = DIAGNOSIS_TO_FINDINGS[diagnosis_normalized]
            for finding, score in curated.items():
                if finding in finding_scores:
                    finding_scores[finding] = max(finding_scores[finding], score)
        
        # Source 2: SNOMED-CT queries (if enabled)
        if self.use_online_apis and self.umls_api_key:
            snomed_findings = self._query_snomed(diagnosis_normalized)
            for finding, score in snomed_findings.items():
                if finding in finding_scores:
                    # Don't override curated scores, only fill gaps
                    if finding_scores[finding] == 0:
                        finding_scores[finding] = score * 0.8  # Slightly lower confidence
        
        # Source 3: RadLex queries (if enabled)
        if self.use_online_apis and self.bioportal_api_key:
            radlex_findings = self._query_radlex(diagnosis_normalized)
            for finding, score in radlex_findings.items():
                if finding in finding_scores:
                    if finding_scores[finding] == 0:
                        finding_scores[finding] = score * 0.75
        
        # Filter low-confidence findings if requested
        if not include_uncertain:
            finding_scores = {f: s for f, s in finding_scores.items() if s >= 0.3}
        
        return finding_scores
    
    def _query_snomed(self, diagnosis: str) -> Dict[str, float]:
        """Query SNOMED-CT for diagnosis-finding relationships."""
        cache_key = f"snomed_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result: Dict[str, float] = {}
        
        # Get SNOMED codes for this diagnosis
        diagnosis_codes = DIAGNOSIS_SNOMED_CODES.get(diagnosis, [])
        
        for code in diagnosis_codes:
            try:
                # Query UMLS REST API for relationships
                url = f"https://uts-ws.nlm.nih.gov/rest/content/current/source/SNOMEDCT_US/{code}/relations"
                params = {"apiKey": self.umls_api_key}
                
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    for rel in data.get("result", []):
                        rel_type = rel.get("additionalRelationLabel", "")
                        target_name = rel.get("relatedIdName", "").lower()
                        
                        # Match to our finding vocabulary
                        if rel_type in ["has_finding", "associated_with", "may_cause"]:
                            for finding in self.target_findings:
                                finding_clean = finding.replace("_", " ")
                                if finding_clean in target_name or target_name in finding_clean:
                                    weight = {"has_finding": 0.9, "associated_with": 0.7, "may_cause": 0.6}.get(rel_type, 0.5)
                                    result[finding] = max(result.get(finding, 0), weight)
            
            except Exception as e:
                logger.debug(f"SNOMED query failed for {code}: {e}")
        
        self.cache[cache_key] = result
        self._save_cache()
        return result
    
    def _query_radlex(self, diagnosis: str) -> Dict[str, float]:
        """Query RadLex for imaging findings."""
        cache_key = f"radlex_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result: Dict[str, float] = {}
        
        try:
            # Query BioPortal SPARQL endpoint
            query = f"""
            PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?finding ?label WHERE {{
                ?disease rdfs:label ?diseaseLabel .
                FILTER(CONTAINS(LCASE(?diseaseLabel), "{diagnosis.replace('_', ' ')}"))
                ?disease <http://radlex.org/has_imaging_finding> ?finding .
                ?finding rdfs:label ?label .
            }}
            LIMIT 30
            """
            
            url = "http://sparql.bioontology.org/sparql"
            headers = {
                "Accept": "application/json",
                "Authorization": f"apikey token={self.bioportal_api_key}"
            }
            
            response = requests.post(url, data={"query": query}, headers=headers, timeout=15)
            if response.status_code == 200:
                data = response.json()
                for binding in data.get("results", {}).get("bindings", []):
                    label = binding.get("label", {}).get("value", "").lower()
                    for finding in self.target_findings:
                        finding_clean = finding.replace("_", " ")
                        if finding_clean in label or label in finding_clean:
                            result[finding] = max(result.get(finding, 0), 0.8)
        
        except Exception as e:
            logger.debug(f"RadLex query failed for {diagnosis}: {e}")
        
        self.cache[cache_key] = result
        self._save_cache()
        return result
    
    def get_all_diagnosis_mappings(self) -> Dict[str, Dict[str, float]]:
        """Get all diagnosis-to-finding mappings from curated knowledge."""
        return DIAGNOSIS_TO_FINDINGS.copy()
    
    def validate_diagnosis(self, diagnosis: str) -> bool:
        """Check if a diagnosis is in our known vocabulary."""
        normalized = normalize_diagnosis_name(diagnosis)
        return normalized in DIAGNOSIS_TO_FINDINGS
    
    def suggest_similar_diagnosis(self, diagnosis: str) -> Optional[str]:
        """Suggest a similar known diagnosis for an unknown one."""
        normalized = normalize_diagnosis_name(diagnosis)
        
        # Try partial matching
        for known in DIAGNOSIS_TO_FINDINGS.keys():
            if normalized in known or known in normalized:
                return known
        
        return None
    
    # ── Dynamic discovery methods (used by DataRegistry) ────────────────
    
    def get_findings_for_diagnosis_dynamic(
        self,
        diagnosis: str,
    ) -> Dict[str, float]:
        """
        Get ALL findings associated with a diagnosis — not limited to any hardcoded list.
        
        Unlike get_findings_for_diagnosis() which only returns scores for TARGET_FINDINGS,
        this method returns EVERY finding the KG sources know about, using their
        natural names (normalized to snake_case). This is used by DataRegistry
        to dynamically build the complete findings vocabulary.
        
        Sources (merged in priority order):
        1. Curated mappings (highest confidence)
        2. SNOMED-CT API relationships (if available)
        3. RadLex API findings (if available)
        
        Args:
            diagnosis: Diagnosis name (will be normalized)
            
        Returns:
            Dict mapping finding names (snake_case) to confidence scores [0, 1]
        """
        diagnosis_normalized = normalize_diagnosis_name(diagnosis)
        result: Dict[str, float] = {}
        
        # Source 1: Curated mappings
        if diagnosis_normalized in CURATED_DIAGNOSIS_TO_FINDINGS:
            curated = CURATED_DIAGNOSIS_TO_FINDINGS[diagnosis_normalized]
            for finding, score in curated.items():
                result[finding] = max(result.get(finding, 0), score)
        
        # Source 2: SNOMED-CT (returns arbitrary finding names, not limited to hardcoded list)
        if self.use_online_apis and self.umls_api_key:
            snomed_findings = self._query_snomed_dynamic(diagnosis_normalized)
            for finding, score in snomed_findings.items():
                if finding not in result:
                    result[finding] = score * 0.8
                else:
                    result[finding] = max(result[finding], score * 0.8)
        
        # Source 3: RadLex (returns arbitrary finding names)
        if self.use_online_apis and self.bioportal_api_key:
            radlex_findings = self._query_radlex_dynamic(diagnosis_normalized)
            for finding, score in radlex_findings.items():
                if finding not in result:
                    result[finding] = score * 0.75
                else:
                    result[finding] = max(result[finding], score * 0.75)
        
        return result
    
    def _query_snomed_dynamic(self, diagnosis: str) -> Dict[str, float]:
        """
        Query SNOMED-CT for ALL findings, returning natural names (not limited to hardcoded list).
        """
        cache_key = f"snomed_dynamic_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result: Dict[str, float] = {}
        
        diagnosis_codes = DIAGNOSIS_SNOMED_CODES.get(diagnosis, [])
        
        # If no known SNOMED code, try searching by name
        if not diagnosis_codes and self.umls_api_key:
            diagnosis_codes = self._search_snomed_code(diagnosis)
        
        for code in diagnosis_codes:
            try:
                url = f"https://uts-ws.nlm.nih.gov/rest/content/current/source/SNOMEDCT_US/{code}/relations"
                params = {"apiKey": self.umls_api_key}
                
                response = requests.get(url, params=params, timeout=10)
                if response.status_code == 200:
                    data = response.json()
                    for rel in data.get("result", []):
                        rel_type = rel.get("additionalRelationLabel", "")
                        target_name = rel.get("relatedIdName", "").lower()
                        
                        if rel_type in ["has_finding", "associated_with", "may_cause",
                                        "finding_site", "clinical_finding"]:
                            # Convert natural name to snake_case finding name
                            finding_name = self._normalize_finding_name(target_name)
                            if finding_name:
                                weight = {
                                    "has_finding": 0.9,
                                    "associated_with": 0.7,
                                    "may_cause": 0.6,
                                    "finding_site": 0.5,
                                    "clinical_finding": 0.8,
                                }.get(rel_type, 0.5)
                                result[finding_name] = max(result.get(finding_name, 0), weight)
            
            except Exception as e:
                logger.debug(f"SNOMED dynamic query failed for {code}: {e}")
        
        self.cache[cache_key] = result
        self._save_cache()
        return result
    
    def _query_radlex_dynamic(self, diagnosis: str) -> Dict[str, float]:
        """
        Query RadLex for ALL imaging findings, returning natural names.
        """
        cache_key = f"radlex_dynamic_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result: Dict[str, float] = {}
        
        try:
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
            
            url = "http://sparql.bioontology.org/sparql"
            headers = {
                "Accept": "application/json",
                "Authorization": f"apikey token={self.bioportal_api_key}"
            }
            
            response = requests.post(url, data={"query": query}, headers=headers, timeout=15)
            if response.status_code == 200:
                data = response.json()
                for binding in data.get("results", {}).get("bindings", []):
                    label = binding.get("label", {}).get("value", "").lower()
                    finding_name = self._normalize_finding_name(label)
                    if finding_name:
                        result[finding_name] = max(result.get(finding_name, 0), 0.8)
        
        except Exception as e:
            logger.debug(f"RadLex dynamic query failed for {diagnosis}: {e}")
        
        self.cache[cache_key] = result
        self._save_cache()
        return result
    
    def _search_snomed_code(self, diagnosis: str) -> List[str]:
        """Search SNOMED-CT for a diagnosis code by name (for unknown diagnoses)."""
        cache_key = f"snomed_search_{diagnosis}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        codes: List[str] = []
        try:
            search_term = diagnosis.replace("_", " ")
            url = "https://uts-ws.nlm.nih.gov/rest/search/current"
            params = {
                "apiKey": self.umls_api_key,
                "string": search_term,
                "sabs": "SNOMEDCT_US",
                "returnIdType": "code",
                "pageSize": 5,
            }
            
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                for result_item in data.get("result", {}).get("results", []):
                    ui = result_item.get("ui", "")
                    if ui and ui != "NONE":
                        codes.append(ui)
        
        except Exception as e:
            logger.debug(f"SNOMED search failed for {diagnosis}: {e}")
        
        self.cache[cache_key] = codes
        self._save_cache()
        return codes
    
    @staticmethod
    def _normalize_finding_name(raw_name: str) -> Optional[str]:
        """
        Convert a raw SNOMED/RadLex finding name to a clean snake_case name.
        
        Examples:
            'Pleural effusion (disorder)' → 'pleural_effusion'
            'Ground glass opacity' → 'ground_glass_opacity'
            'Calcification of lung' → 'calcification'
        """
        if not raw_name:
            return None
        
        # Remove parenthetical qualifiers
        import re
        name = re.sub(r'\s*\([^)]*\)\s*', ' ', raw_name).strip()
        
        # Remove trailing preposition phrases that aren't meaningful
        name = re.sub(r'\s+of\s+(the\s+)?(lung|chest|thorax|body).*$', '', name, flags=re.IGNORECASE)
        
        # Normalize to snake_case
        name = name.lower().strip()
        name = re.sub(r'[^a-z0-9\s]', '', name)
        name = re.sub(r'\s+', '_', name)
        
        # Skip very short or empty names
        if not name or len(name) < 3:
            return None
        
        return name
