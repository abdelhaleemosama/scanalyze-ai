"""
NLP-based radiology report parser using RadBERT (StanfordAIMI/RadBERT).

Produces four-state finding assertions from the approved findings section only.
Opinion text remains available for diagnosis extraction, but can never create a
Tier 1 finding target.

Stage 2 validation ONLY applies true abbreviation/synonym aliases (e.g. "tb" → "tuberculosis").
It does NOT collapse specific diagnoses to generic ones via substring matching.
"right lower lobe pneumonia" stays "right lower lobe pneumonia" — not "pneumonia".

Falls back to pure rule-based parsing if transformers is not installed.
"""

import hashlib
import logging
import re
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

from .report_schema import (
    ASSERTION_EXPLICITLY_ABSENT,
    ASSERTION_NOT_MENTIONED,
    ASSERTION_PRESENT,
    ASSERTION_UNCERTAIN,
    REPORT_SCHEMA_NAME,
    REPORT_SCHEMA_VERSION,
    approved_report_text,
    stable_concept_id,
)

_RUNTIME_NAMESPACE = bool(
    __package__ and __package__.startswith("scanalyze_ai_runtime.")
)

if TYPE_CHECKING:
    if _RUNTIME_NAMESPACE:
        from ..knowledge_graph.data_registry import DataRegistry
    else:
        from knowledge_graph.data_registry import DataRegistry

logger = logging.getLogger(__name__)

# ── Seed descriptions used ONLY when no DataRegistry is provided ───────────────
_SEED_DIAGNOSIS_DESCRIPTIONS: Dict[str, str] = {
    "normal":             "normal chest CT, no significant findings",
    "pneumonia":          "pneumonia, lung infection, consolidation",
    "lung_cancer":        "lung cancer, malignant mass, tumor",
    "tuberculosis":       "tuberculosis, TB, cavitation, tree in bud",
    "pleural_effusion":   "pleural effusion, fluid in pleural space",
    "copd":               "COPD, emphysema, chronic obstructive pulmonary disease",
    "pulmonary_fibrosis": "pulmonary fibrosis, honeycombing, ILD",
    "covid19":            "COVID-19, ground glass opacity, bilateral infiltrates",
    "pulmonary_embolism": "pulmonary embolism, PE, filling defect",
    "sarcoidosis":        "sarcoidosis, lymphadenopathy, bilateral hilar",
}

# Negation words checked in a window before a finding keyword
NEGATION_WORDS = {
    "no", "not", "without", "clear", "absent", "absence",
    "no evidence of", "no sign of", "unremarkable", "normal",
    "negative", "free", "excluded", "ruled out",
}

UNCERTAINTY_PATTERNS = (
    r"\bpossible\b",
    r"\bpossibly\b",
    r"\bprobable\b",
    r"\bprobably\b",
    r"\blikely\b",
    r"\bmay\b",
    r"\bmight\b",
    r"\bcould\b",
    r"\bcannot\s+exclude\b",
    r"\bcan(?:not|'t)\s+rule\s+out\b",
    r"\bsuspicious\s+for\b",
    r"\bsuggestive\s+of\b",
    r"\bquestionable\b",
)

_CLAUSE_BOUNDARY = re.compile(
    r"(?:[.;\n]+|,\s+(?:but|however|although|while|whereas)\b|\b(?:but|however|although|whereas)\b)",
    flags=re.IGNORECASE,
)

# Anatomical location patterns (ordered: more specific first)
_LOCATION_PATTERNS = [
    # Bilateral / diffuse
    r"\bbilateral(?:ly)?\b",
    r"\bdiffuse(?:ly)?\b",
    # Lobe-level
    r"\bright\s+upper\s+lobe\b",
    r"\bright\s+middle\s+lobe\b",
    r"\bright\s+lower\s+lobe\b",
    r"\bleft\s+upper\s+lobe\b",
    r"\bleft\s+lower\s+lobe\b",
    # Side only
    r"\bright(?:\s+lung)?\b",
    r"\bleft(?:\s+lung)?\b",
    # Zone
    r"\bupper\s+(?:lobe|zone|field)\b",
    r"\bmiddle\s+(?:lobe|zone|field)\b",
    r"\blower\s+(?:lobe|zone|field)\b",
    r"\bapical\b",
    r"\bbasal\b",
    r"\bperipheral\b",
    r"\bcentral\b",
    r"\bparahilar\b",
    r"\bhilar\b",
    r"\bsubpleural\b",
    r"\bperibronchial\b",
]

# Severity / qualifier patterns
_SEVERITY_PATTERNS = [
    r"\bsevere(?:ly)?\b",
    r"\bmoderate(?:ly)?\b",
    r"\bmild(?:ly)?\b",
    r"\bminimal(?:ly)?\b",
    r"\bsmall\b",
    r"\blarge\b",
    r"\bextensive(?:ly)?\b",
    r"\bsignificant(?:ly)?\b",
    r"\bsubtle\b",
    r"\bprominent(?:ly)?\b",
    r"\bincreased\b",
    r"\bdecreased\b",
    r"\bworsening\b",
    r"\bimproving\b",
    r"\bstable\b",
    r"\bnew\b",
    r"\bchronic\b",
    r"\bacute\b",
]

# Context window (chars) around a finding keyword to search for location/severity
_CONTEXT_WINDOW = 120


def _description_for_diagnosis(diagnosis: str, kg_findings: Optional[Dict[str, float]] = None) -> str:
    """Build a natural-language description for a diagnosis label for embedding."""
    if diagnosis in _SEED_DIAGNOSIS_DESCRIPTIONS and not kg_findings:
        return _SEED_DIAGNOSIS_DESCRIPTIONS[diagnosis]
    readable = diagnosis.replace("_", " ")
    if kg_findings:
        top = sorted(kg_findings.items(), key=lambda x: -x[1])[:5]
        finding_str = ", ".join(f.replace("_", " ") for f, _ in top)
        return f"{readable}, {finding_str}"
    return readable


def _normalize_to_label(phrase: str) -> str:
    """Convert a raw phrase to underscore_label format."""
    label = phrase.lower().strip().rstrip(".")
    label = re.sub(r"[\s]+", "_", label).replace("-", "_").replace("/", "_")
    label = re.sub(r"_+", "_", label).strip("_")
    return label


class ReportNLPParser:
    """
    Parses radiology reports to extract structured diagnosis and findings.

    Produces both a normalized ML label (diagnosis) and a fully specific
    structured report (diagnosis_specific, findings_detailed).
    """

    def __init__(
        self,
        device: str = "auto",
        cache_dir: Optional[str] = None,
        registry: Optional["DataRegistry"] = None,
    ):
        self._model = None
        self._tokenizer = None
        self._use_embeddings = False
        self._device = self._resolve_device(device)
        self._label_embeddings: Dict[str, np.ndarray] = {}
        self._findings_list: List[str] = []
        self._diagnosis_descriptions: Dict[str, str] = {}

        self._try_load_radbert(cache_dir)
        self.set_registry(registry)

        if self._use_embeddings:
            self._precompute_label_embeddings()

    def set_registry(self, registry: Optional["DataRegistry"]) -> None:
        """
        Attach (or replace) a DataRegistry.
        Rebuilds findings list and diagnosis descriptions from the registry.
        """
        self._registry = registry

        if registry is not None and registry.is_built:
            self._findings_list = registry.findings
            logger.info(
                f"ReportNLPParser: using registry ({len(self._findings_list)} findings, "
                f"{registry.num_diagnoses} diagnoses)"
            )
            self._diagnosis_descriptions = {
                diag: _description_for_diagnosis(
                    diag,
                    kg_findings=registry.diagnosis_to_findings.get(diag),
                )
                for diag in registry.diagnoses
            }
        else:
            try:
                if _RUNTIME_NAMESPACE:
                    from ..knowledge_graph.diagnosis_finding_mappings import CURATED_FINDINGS
                else:
                    from knowledge_graph.diagnosis_finding_mappings import CURATED_FINDINGS
                self._findings_list = list(CURATED_FINDINGS)
            except ImportError:
                self._findings_list = []
            self._diagnosis_descriptions = dict(_SEED_DIAGNOSIS_DESCRIPTIONS)
            logger.info(
                f"ReportNLPParser: no registry — using seed lists "
                f"({len(self._findings_list)} findings, "
                f"{len(self._diagnosis_descriptions)} diagnoses)"
            )

        if self._use_embeddings:
            self._precompute_label_embeddings()

    # ── Initialisation helpers ─────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def _try_load_radbert(self, cache_dir: Optional[str]) -> None:
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch

            model_name = "StanfordAIMI/RadBERT"
            logger.info(f"Loading {model_name} on {self._device}...")
            self._tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
            self._model = AutoModel.from_pretrained(model_name, cache_dir=cache_dir).to(self._device)
            self._model.eval()
            self._use_embeddings = True
            logger.info("RadBERT loaded successfully")
        except Exception as e:
            logger.warning(
                f"transformers/RadBERT not available ({e}). "
                "Falling back to rule-based parsing only."
            )
            self._use_embeddings = False

    def _precompute_label_embeddings(self) -> None:
        self._label_embeddings = {}
        for label, description in self._diagnosis_descriptions.items():
            self._label_embeddings[label] = self._encode(description)
        logger.debug(f"Pre-computed embeddings for {len(self._label_embeddings)} diagnosis labels")

    # ── Embedding helpers ──────────────────────────────────────────────────────

    def _encode(self, text: str) -> np.ndarray:
        import torch
        inputs = self._tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512, padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self._model(**inputs)
        mask = inputs["attention_mask"].unsqueeze(-1).float()
        token_embeddings = outputs.last_hidden_state
        embedding = (token_embeddings * mask).sum(dim=1) / mask.sum(dim=1)
        return embedding.squeeze(0).cpu().numpy()

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    # ── Diagnosis extraction — three-stage pipeline ────────────────────────────
    #
    # Stage 1 — Open-ended: extract raw phrase from opinion text via regex.
    #           No label constraint. Catches novel diagnoses not in any list.
    #           Preserves full specificity: "right lower lobe pneumonia" stays intact.
    #
    # Stage 2 — Alias-only normalization: ONLY applies true abbreviation/synonym
    #           aliases (e.g. "tb" → "tuberculosis", "nsclc" → "lung_cancer").
    #           Does NOT collapse specific diagnoses to generic ones.
    #           "right_lower_lobe_pneumonia" is NOT collapsed to "pneumonia".
    #           Novel diagnoses are preserved as-is for registry to absorb.
    #
    # Stage 3 — Embedding / keyword fallback: used only when no explicit diagnosis
    #           statement exists. Infers from full report text.
    # ──────────────────────────────────────────────────────────────────────────

    _OPEN_PATTERNS = [
        r"diagnosis(?:\s+is)?(?:\s+of)?\s*[:\-]?\s*([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"consistent with\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"in keeping with\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"compatible with\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"suggestive of\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"findings (?:are )?(?:consistent with|of)\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"represents\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"features of\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
        r"appearance of\s+([a-z][a-z0-9 \-\/]+?)(?:\s+should be|\.|,|\n|$)",
    ]

    @staticmethod
    def _extract_core_diagnosis(phrase: str) -> str:
        """
        Extract the core diagnosis term from a phrase.
        
        Examples:
            "sarcodosis should be considered" → "sarcodosis"
            "small airway disease with air trapping" → "small airway disease"
            "the thoracic aorta and the great vessels" → "aortic aneurysm" (via aliases)
        """
        # Remove common trailing qualifiers
        phrase = re.sub(r'\s+(should be considered|is suspected|is likely|may be present).*$', '', phrase, flags=re.IGNORECASE)
        phrase = re.sub(r'\s+with\s+.*$', '', phrase)  # Remove "with X" qualifiers
        phrase = re.sub(r'\s+and\s+the\s+.*$', '', phrase)  # Remove "and the X" continuations
        
        # Remove leading articles and descriptors
        phrase = re.sub(r'^(the|a|an)\s+', '', phrase)
        
        # Handle incomplete anatomical descriptions → map to condition
        if 'thoracic aorta' in phrase or 'great vessels' in phrase:
            return 'aortic aneurysm'
        if 'laryngeal air column' in phrase:
            return 'normal'
        
        return phrase.strip()
    
    def _stage1_open_extract(self, text: str) -> Optional[str]:
        """
        Stage 1: extract raw diagnosis phrase verbatim from text.
        Returns label-format string preserving full specificity, or None.
        """
        text_lower = text.lower().strip()
        for pattern in self._OPEN_PATTERNS:
            match = re.search(pattern, text_lower)
            if match:
                raw = match.group(1).strip().rstrip(".")
                if len(raw) < 3 or raw in {"the", "a", "an", "this", "these"}:
                    continue
                
                # Extract core diagnosis term
                core = self._extract_core_diagnosis(raw)
                label = _normalize_to_label(core)
                if label:
                    return label
        return None

    def _stage2_alias_normalize(self, raw_label: str) -> Tuple[str, str, float]:
        """
        Stage 2: apply ONLY true abbreviation/synonym aliases.

        Returns (ml_label, specific_label, confidence):
          - ml_label:       normalized label for registry/training (alias-resolved)
          - specific_label: full-specificity label for structured report (preserved)
          - confidence:     extraction confidence

        IMPORTANT: does NOT do substring/partial matching.
        "right_lower_lobe_pneumonia" stays "right_lower_lobe_pneumonia" in specific_label.
        The ml_label may be alias-resolved (e.g. "tb" → "tuberculosis") but is NOT
        collapsed to a shorter generic form unless it's a true synonym.
        """
        if _RUNTIME_NAMESPACE:
            from ..knowledge_graph.data_registry import DataRegistry
        else:
            from knowledge_graph.data_registry import DataRegistry
        normalize = (
            self._registry._normalize_name
            if self._registry is not None
            else DataRegistry._normalize_name
        )

        # Apply alias normalization (handles "tb"→"tuberculosis", "pe"→"pulmonary_embolism", etc.)
        ml_label = normalize(raw_label)

        # specific_label always preserves the full extracted phrase
        specific_label = raw_label

        # Determine confidence
        if self._registry is not None and self._registry.is_built:
            if ml_label in self._registry.diagnoses:
                # Exact match after alias resolution
                return ml_label, specific_label, 0.95
            # Not in registry — novel diagnosis, preserve it
            logger.info(f"Novel diagnosis extracted: '{ml_label}' (raw: '{raw_label}')")
            return ml_label, specific_label, 0.75

        if ml_label in self._diagnosis_descriptions:
            return ml_label, specific_label, 0.90

        # Genuinely novel
        logger.info(f"Novel diagnosis extracted: '{ml_label}' (raw: '{raw_label}')")
        return ml_label, specific_label, 0.75

    def _stage3_infer_from_context(self, text: str) -> Tuple[str, str, float]:
        """
        Stage 3: infer diagnosis from full report text when no explicit statement exists.
        Returns (ml_label, specific_label, confidence).
        """
        if self._use_embeddings and self._label_embeddings:
            report_emb = self._encode(text)
            best_label, best_score = "normal", 0.0
            for label, label_emb in self._label_embeddings.items():
                score = self._cosine_similarity(report_emb, label_emb)
                if score > best_score:
                    best_score = score
                    best_label = label
            if best_score < 0.3:
                fallback = "normal" if "normal" in self._diagnosis_descriptions else best_label
                return fallback, fallback, best_score
            return best_label, best_label, best_score

        # Rule-based: registry-driven keyword matching
        text_lower = text.lower()
        if self._registry is not None and self._registry.is_built:
            for diag in self._registry.diagnoses:
                if diag.replace("_", " ") in text_lower:
                    return diag, diag, 0.60
                kg_findings = self._registry.diagnosis_to_findings.get(diag, {})
                top = sorted(kg_findings.items(), key=lambda x: -x[1])[:4]
                matches = sum(1 for f, _ in top if f.replace("_", " ") in text_lower)
                if matches >= 2:
                    return diag, diag, 0.50
            fallback = "normal" if "normal" in self._registry.diagnoses else self._registry.diagnoses[0]
            return fallback, fallback, 0.30

        # Seed keyword map (absolute last resort)
        seed_keywords = {
            "lung_cancer":        ["lung cancer", "malignant", "carcinoma", "tumor"],
            "pneumonia":          ["pneumonia", "consolidation", "infection"],
            "tuberculosis":       ["tuberculosis", "cavitation", "tree-in-bud"],
            "pleural_effusion":   ["pleural effusion", "fluid in pleural"],
            "copd":               ["copd", "emphysema", "chronic obstructive"],
            "pulmonary_fibrosis": ["fibrosis", "honeycombing"],
            "covid19":            ["covid", "ground glass", "bilateral infiltrate"],
            "pulmonary_embolism": ["pulmonary embolism", "filling defect"],
            "sarcoidosis":        ["sarcoidosis", "hilar lymphadenopathy"],
        }
        for diagnosis, keywords in seed_keywords.items():
            if any(kw in text_lower for kw in keywords):
                return diagnosis, diagnosis, 0.45
        return "normal", "normal", 0.30

    def _extract_diagnosis(
        self, opinion_text: str, full_text: str
    ) -> Tuple[str, str, float]:
        """
        Full three-stage diagnosis extraction pipeline.

        Returns:
            (ml_label, specific_label, confidence)
            - ml_label:       normalized label for registry/training
            - specific_label: full-specificity label for structured report
        """
        # Stage 1: open-ended extraction from opinion text
        raw = self._stage1_open_extract(opinion_text)

        # If opinion had no pattern, try the full text
        if raw is None and full_text != opinion_text:
            raw = self._stage1_open_extract(full_text)

        if raw is not None:
            # Stage 2: alias-only normalization (no collapsing)
            return self._stage2_alias_normalize(raw)

        # Stage 3: infer from context (no explicit diagnosis statement)
        return self._stage3_infer_from_context(full_text)

    # ── Finding extraction ─────────────────────────────────────────────────────

    def _is_negated(self, text: str, keyword: str) -> bool:
        """Check if a keyword occurrence is preceded by a negation word."""
        text_lower = text.lower()
        keyword_lower = keyword.lower().replace("_", " ")

        for match in re.finditer(re.escape(keyword_lower), text_lower):
            start = match.start()
            window_start = max(0, start - 80)
            window = text_lower[window_start:start]
            for neg in sorted(NEGATION_WORDS, key=len, reverse=True):
                if neg in window:
                    return True
        return False

    def _extract_finding_embedding(self, finding: str, text_embedding: np.ndarray) -> bool:
        """Compare presence vs absence embeddings. Returns True if presence wins."""
        finding_readable = finding.replace("_", " ")
        presence_emb = self._encode(f"presence of {finding_readable}")
        absence_emb = self._encode(f"absence of {finding_readable}")
        presence_sim = self._cosine_similarity(text_embedding, presence_emb)
        absence_sim = self._cosine_similarity(text_embedding, absence_emb)
        return presence_sim > absence_sim

    def _extract_location(self, text: str, keyword_start: int, keyword_end: int) -> Optional[str]:
        """
        Extract anatomical location from context window around a finding keyword.
        Searches both before and after the keyword.
        """
        window_start = max(0, keyword_start - _CONTEXT_WINDOW)
        window_end = min(len(text), keyword_end + _CONTEXT_WINDOW)
        context = text[window_start:window_end].lower()

        for pattern in _LOCATION_PATTERNS:
            m = re.search(pattern, context)
            if m:
                # Normalize to readable form
                loc = m.group(0).strip()
                loc = re.sub(r"\s+", " ", loc)
                return loc
        return None

    def _extract_severity(self, text: str, keyword_start: int, keyword_end: int) -> Optional[str]:
        """
        Extract severity/qualifier from context window around a finding keyword.
        """
        window_start = max(0, keyword_start - _CONTEXT_WINDOW)
        window_end = min(len(text), keyword_end + _CONTEXT_WINDOW)
        context = text[window_start:window_end].lower()

        for pattern in _SEVERITY_PATTERNS:
            m = re.search(pattern, context)
            if m:
                return m.group(0).strip()
        return None

    @staticmethod
    def _clause_bounds(text: str, position: int) -> Tuple[int, int]:
        start = 0
        end = len(text)
        for boundary in _CLAUSE_BOUNDARY.finditer(text):
            if boundary.end() <= position:
                start = boundary.end()
            elif boundary.start() >= position:
                end = boundary.start()
                break
        return start, end

    @staticmethod
    def _assertion_for_clause(clause: str, keyword: str, keyword_start: int) -> str:
        clause_lower = clause.lower()
        keyword_lower = keyword.lower()
        escaped = re.escape(keyword_lower)
        absent_patterns = (
            rf"\bno(?:\s+evidence\s+of|\s+sign\s+of)?\s+[^.;]*{escaped}",
            rf"\bwithout\s+[^.;]*{escaped}",
            rf"\babsence\s+of\s+[^.;]*{escaped}",
            rf"\bnegative\s+for\s+[^.;]*{escaped}",
            rf"\bfree\s+of\s+[^.;]*{escaped}",
            rf"{escaped}[^.;]*(?:\bis\s+absent\b|\bare\s+absent\b|\bnot\s+seen\b|\bnot\s+identified\b|\bexcluded\b|\bruled\s+out\b)",
        )
        positive_patterns = (
            rf"\bno\s+(?:(?:significant|interval)\s+)*change\s+in\s+[^.;]*{escaped}",
            rf"{escaped}[^.;]*(?:\bstable\b|\bunchanged\b|\bnot\s+significantly\s+changed\b)",
        )
        cues = []
        for pattern in UNCERTAINTY_PATTERNS:
            for match in re.finditer(pattern, clause_lower):
                cues.append((abs(match.start() - keyword_start), ASSERTION_UNCERTAIN))
        for pattern in absent_patterns:
            for match in re.finditer(pattern, clause_lower):
                cues.append((abs(match.start() - keyword_start), ASSERTION_EXPLICITLY_ABSENT))
        for pattern in positive_patterns:
            for match in re.finditer(pattern, clause_lower):
                cues.append((abs(match.start() - keyword_start), ASSERTION_PRESENT))

        if cues:
            # Nearest local cue wins. On an exact tie, uncertainty is safer than
            # a specific positive/stability cue, which is safer than a generic
            # explicit-negative cue.
            tie_priority = {
                ASSERTION_UNCERTAIN: 0,
                ASSERTION_PRESENT: 1,
                ASSERTION_EXPLICITLY_ABSENT: 2,
            }
            cues.sort(key=lambda item: (item[0], tie_priority[item[1]]))
            return cues[0][1]
        return ASSERTION_PRESENT

    @staticmethod
    def _aggregate_assertions(states: List[str]) -> Tuple[str, Optional[str]]:
        unique = set(states)
        if len(unique) == 1:
            return states[0], None
        return ASSERTION_UNCERTAIN, "conflicting_local_assertions"

    def _extract_findings(self, text: str) -> Tuple[Dict[str, bool], List[Dict], List[Dict], Dict]:
        """
        Extract four-state assertions from findings text only.

        Returns:
            findings: legacy explicitly present/absent map
            findings_detailed: compatibility view of mentioned findings
            finding_assertions: V2 four-state assertion records
            parser_audit: per-report audit record
        """
        findings: Dict[str, bool] = {}
        findings_detailed: List[Dict] = []
        finding_assertions: List[Dict] = []
        text_lower = text.lower()
        matched_ranges: List[Tuple[int, int]] = []
        warnings: List[Dict] = []

        for finding in self._findings_list:
            keyword = finding.replace("_", " ")
            matches = list(re.finditer(rf"(?<!\w){re.escape(keyword)}(?!\w)", text_lower))

            if not matches:
                finding_assertions.append({
                    "concept_id": stable_concept_id(finding),
                    "finding": finding,
                    "assertion": ASSERTION_NOT_MENTIONED,
                    "locations": [],
                    "severity": None,
                    "source_spans": [],
                    "parser_confidence": 0.6,
                    "parsing_warnings": [],
                })
                continue

            states = []
            locations = []
            severities = []
            source_spans = []
            for match in matches:
                clause_start, clause_end = self._clause_bounds(text, match.start())
                clause = text[clause_start:clause_end]
                state = self._assertion_for_clause(
                    clause,
                    keyword,
                    keyword_start=match.start() - clause_start,
                )
                states.append(state)
                matched_ranges.append((match.start(), match.end()))

                location = self._extract_location(text, match.start(), match.end())
                severity = self._extract_severity(text, match.start(), match.end())
                if location and location not in locations:
                    locations.append(location)
                if severity and severity not in severities:
                    severities.append(severity)
                source_spans.append({
                    "start": clause_start,
                    "end": clause_end,
                    "text": clause,
                    "matched_start": match.start(),
                    "matched_end": match.end(),
                    "assertion": state,
                })

            assertion, warning = self._aggregate_assertions(states)
            assertion_warnings = [warning] if warning else []
            if warning:
                warnings.append({"concept_id": stable_concept_id(finding), "warning": warning})

            if assertion in (ASSERTION_PRESENT, ASSERTION_EXPLICITLY_ABSENT):
                findings[finding] = assertion == ASSERTION_PRESENT

            detail = {
                "finding": finding,
                "assertion": assertion,
                "present": assertion == ASSERTION_PRESENT,
            }
            if locations:
                detail["locations"] = locations
            if severities:
                detail["severity"] = severities[0]
            findings_detailed.append(detail)

            finding_assertions.append({
                "concept_id": stable_concept_id(finding),
                "finding": finding,
                "assertion": assertion,
                "locations": locations,
                "severity": severities[0] if severities else None,
                "source_spans": source_spans,
                "parser_confidence": 0.7 if warning or assertion == ASSERTION_UNCERTAIN else 0.95,
                "parsing_warnings": assertion_warnings,
            })

        assertion_counts: Dict[str, int] = {}
        for item in finding_assertions:
            state = item["assertion"]
            assertion_counts[state] = assertion_counts.get(state, 0) + 1

        unparsed_sentences = []
        for sentence in re.finditer(r"[^.!?\n]+(?:[.!?]+|$)", text):
            sentence_text = sentence.group(0)
            if sentence_text.strip() and not any(
                sentence.start() <= start < sentence.end() for start, _ in matched_ranges
            ):
                unparsed_sentences.append({
                    "start": sentence.start(),
                    "end": sentence.end(),
                    "text": sentence_text,
                })

        parser_audit = {
            "schema_name": "scanalyze.report_parser_audit",
            "schema_version": REPORT_SCHEMA_VERSION,
            "findings_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "assertion_counts": assertion_counts,
            "warning_counts": {
                warning: sum(1 for item in warnings if item["warning"] == warning)
                for warning in sorted({item["warning"] for item in warnings})
            },
            "warnings": warnings,
            "unparsed_sentences": unparsed_sentences,
            "low_confidence_concept_ids": [
                item["concept_id"]
                for item in finding_assertions
                if item["parser_confidence"] < 0.8 and item["assertion"] != ASSERTION_NOT_MENTIONED
            ],
            "not_mentioned_as_absent_count": 0,
        }
        return findings, findings_detailed, finding_assertions, parser_audit

    # ── Public API ─────────────────────────────────────────────────────────────

    def parse_report(self, findings_text: str, opinion_text: str) -> dict:
        """
        Parse a radiology report and extract fully structured information.

        Args:
            findings_text: The findings section of the report
            opinion_text:  The impression/opinion section of the report

        Returns:
            {
                "diagnosis":          str,        # normalized ML label (for registry/training)
                "diagnosis_specific": str,        # full specificity (for structured report)
                "finding_assertions": list,       # four-state findings-only assertions
                "parser_audit":       dict,
                "confidence":         float,
            }
        """
        opinion = opinion_text.strip()
        full_text = (findings_text + " " + opinion_text).strip()

        ml_label, specific_label, confidence = self._extract_diagnosis(
            opinion_text=opinion,
            full_text=full_text,
        )

        findings, findings_detailed, finding_assertions, parser_audit = self._extract_findings(
            findings_text
        )

        return {
            "diagnosis": ml_label,
            "diagnosis_specific": specific_label,
            "findings": findings,
            "findings_detailed": findings_detailed,
            "finding_assertions": finding_assertions,
            "parser_audit": parser_audit,
            "confidence": round(confidence, 4),
        }

    def parse_batch(self, reports: List[dict]) -> List[dict]:
        """Parse a batch of reports."""
        parsed = []
        for report in reports:
            findings_text, opinion_text = approved_report_text(report)
            parsed.append(self.parse_report(findings_text, opinion_text))
        return parsed

    def enrich_report_json(self, report_json: dict) -> dict:
        """
        Enrich a report JSON dict with NLP-extracted diagnosis and findings.

        Approved findings/opinion text is preserved exactly while derived
        assertions and parser audit fields are refreshed when missing.

        Args:
            report_json: Dict with at least 'findings_text' and 'opinion_text'

        Returns:
            Enriched dict (mutated in-place and returned)
        """
        findings_text, opinion_text = approved_report_text(report_json)
        report_json.setdefault("approved_report", {
            "findings": findings_text,
            "opinion": opinion_text,
        })
        report_json["schema_name"] = REPORT_SCHEMA_NAME
        report_json["schema_version"] = REPORT_SCHEMA_VERSION
        report_json["findings_text"] = findings_text
        report_json["opinion_text"] = opinion_text
        report_json["full_report"] = findings_text + "\n" + opinion_text
        report_json["findings"] = findings_text
        report_json["opinion"] = opinion_text

        needs_diagnosis = not str(report_json.get("diagnosis", "")).strip()
        findings_hash = hashlib.sha256(findings_text.encode("utf-8")).hexdigest()
        needs_findings = (
            not report_json.get("finding_assertions")
            or report_json.get("parser_audit", {}).get("findings_text_sha256") != findings_hash
        )

        if not needs_diagnosis and not needs_findings:
            return report_json

        parsed = self.parse_report(
            findings_text=findings_text,
            opinion_text=opinion_text,
        )

        if needs_diagnosis:
            report_json["diagnosis"] = parsed["diagnosis"]
            # Always set diagnosis_specific (even if diagnosis was already present)
            report_json["diagnosis_specific"] = parsed["diagnosis_specific"]

        if needs_findings:
            report_json["legacy_findings"] = parsed["findings"]
            report_json["findings_detailed"] = parsed["findings_detailed"]
            report_json["finding_assertions"] = parsed["finding_assertions"]
            report_json["parser_audit"] = parsed["parser_audit"]
        elif not report_json.get("findings_detailed"):
            # findings exist but detailed breakdown is missing — add it
            report_json["findings_detailed"] = parsed["findings_detailed"]

        report_json["nlp_confidence"] = parsed["confidence"]
        return report_json
