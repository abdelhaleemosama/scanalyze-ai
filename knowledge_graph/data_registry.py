"""
DataRegistry: Dynamic discovery of findings and diagnoses from data + knowledge graphs.

Instead of hardcoding findings and diagnoses, this module:
1. Scans Tier 1 data directories to discover all diagnoses (folder names)
2. Scans Tier 2 JSON reports to discover additional diagnoses and findings
3. Queries SNOMED-CT / RadLex KGs for EACH diagnosis to discover ALL associated findings
4. Unions everything into a complete, extensible registry
5. Serializes to JSON alongside checkpoints for reproducible inference

The medical knowledge graphs define what findings are relevant — not the developer.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, Any

import numpy as np

logger = logging.getLogger(__name__)


class DataRegistry:
    """
    Dynamic registry of findings, diagnoses, and their KG-derived mappings.
    
    Built automatically from data + knowledge graph queries.
    Saved/loaded alongside model checkpoints.
    
    Usage:
        # Build from data
        registry = DataRegistry()
        registry.build_from_data(
            tier1_data_dir="/path/to/tier1",
            tier2_data_dir="/path/to/tier2",
            use_online_apis=True,
        )
        
        # Use dynamically
        print(registry.num_findings)    # however many the KG found
        print(registry.num_diagnoses)   # however many exist in data
        soft_labels = registry.get_soft_labels("pneumonia")
        
        # Save with checkpoint
        registry.save("output/registry.json")
        
        # Load at inference
        registry = DataRegistry.load("output/registry.json")
    """
    
    def __init__(self):
        self._findings: List[str] = []
        self._diagnoses: List[str] = []
        self._finding_to_index: Dict[str, int] = {}
        self._index_to_finding: Dict[int, str] = {}
        self._diagnosis_to_index: Dict[str, int] = {}
        self._index_to_diagnosis: Dict[int, str] = {}
        self._diagnosis_to_findings: Dict[str, Dict[str, float]] = {}
        self._is_built = False
    
    # ── Properties ──────────────────────────────────────────────────────
    
    @property
    def findings(self) -> List[str]:
        return list(self._findings)
    
    @property
    def diagnoses(self) -> List[str]:
        return list(self._diagnoses)
    
    @property
    def num_findings(self) -> int:
        return len(self._findings)
    
    @property
    def num_diagnoses(self) -> int:
        return len(self._diagnoses)
    
    @property
    def finding_to_index(self) -> Dict[str, int]:
        return dict(self._finding_to_index)
    
    @property
    def index_to_finding(self) -> Dict[int, str]:
        return dict(self._index_to_finding)
    
    @property
    def diagnosis_to_index(self) -> Dict[str, int]:
        return dict(self._diagnosis_to_index)
    
    @property
    def index_to_diagnosis(self) -> Dict[int, str]:
        return dict(self._index_to_diagnosis)
    
    @property
    def diagnosis_to_findings(self) -> Dict[str, Dict[str, float]]:
        return {k: dict(v) for k, v in self._diagnosis_to_findings.items()}
    
    @property
    def is_built(self) -> bool:
        return self._is_built
    
    # ── Build from data ─────────────────────────────────────────────────
    
    def build_from_data(
        self,
        tier1_data_dir: Optional[str] = None,
        tier2_data_dir: Optional[str] = None,
        use_online_apis: bool = True,
        umls_api_key: Optional[str] = None,
        bioportal_api_key: Optional[str] = None,
        kg_cache_path: Optional[str] = None,
    ) -> 'DataRegistry':
        """
        Build the registry by scanning data and querying knowledge graphs.
        
        Steps:
        1. Discover diagnoses from Tier 1 folders + Tier 2 JSONs
        2. Discover any explicit findings from Tier 2 JSONs
        3. Query KGs for each diagnosis → collect ALL returned findings
        4. Merge everything into sorted, indexed lists
        
        Args:
            tier1_data_dir: Path to Tier 1 data (diagnosis-named folders)
            tier2_data_dir: Path to Tier 2 data (with reports/ JSON dir)
            use_online_apis: Whether to query SNOMED-CT / RadLex APIs
            umls_api_key: UMLS API key (or set UMLS_API_KEY env var)
            bioportal_api_key: BioPortal API key (or set BIOPORTAL_API_KEY env var)
            kg_cache_path: Path to cache KG API responses
            
        Returns:
            self (for chaining)
        """
        logger.info("Building DataRegistry from data + knowledge graphs...")
        
        # Step 1: Discover diagnoses
        discovered_diagnoses: Set[str] = set()
        discovered_findings: Set[str] = set()
        
        if tier1_data_dir:
            tier1_diagnoses = self._scan_tier1_diagnoses(tier1_data_dir)
            discovered_diagnoses.update(tier1_diagnoses)
            logger.info(f"  Tier 1: discovered {len(tier1_diagnoses)} diagnoses from folders")
        
        if tier2_data_dir:
            tier2_diagnoses, tier2_findings = self._scan_tier2_data(tier2_data_dir)
            discovered_diagnoses.update(tier2_diagnoses)
            discovered_findings.update(tier2_findings)
            logger.info(f"  Tier 2: discovered {len(tier2_diagnoses)} diagnoses, {len(tier2_findings)} findings from JSONs")
        
        if not discovered_diagnoses:
            raise ValueError(
                "No diagnoses discovered. Provide tier1_data_dir (with diagnosis-named folders) "
                "or tier2_data_dir (with reports/*.json files)."
            )
        
        logger.info(f"  Total discovered diagnoses: {len(discovered_diagnoses)}")
        
        # Step 2: Query KGs for each diagnosis → get ALL associated findings
        kg_findings, kg_mappings = self._query_kg_for_all_diagnoses(
            diagnoses=discovered_diagnoses,
            use_online_apis=use_online_apis,
            umls_api_key=umls_api_key,
            bioportal_api_key=bioportal_api_key,
            cache_path=kg_cache_path,
        )
        discovered_findings.update(kg_findings)
        
        logger.info(f"  KG returned {len(kg_findings)} findings across all diagnoses")
        logger.info(f"  Total unique findings: {len(discovered_findings)}")
        
        # Step 3: Build sorted, indexed lists
        self._findings = sorted(discovered_findings)
        self._diagnoses = sorted(discovered_diagnoses)
        
        self._finding_to_index = {f: i for i, f in enumerate(self._findings)}
        self._index_to_finding = {i: f for i, f in enumerate(self._findings)}
        self._diagnosis_to_index = {d: i for i, d in enumerate(self._diagnoses)}
        self._index_to_diagnosis = {i: d for i, d in enumerate(self._diagnoses)}
        
        # Step 4: Store diagnosis→findings mappings (re-index to our finding list)
        self._diagnosis_to_findings = {}
        for diagnosis, findings_map in kg_mappings.items():
            self._diagnosis_to_findings[diagnosis] = {
                f: score for f, score in findings_map.items()
                if f in self._finding_to_index
            }
        
        # For diagnoses with no KG mappings, store empty
        for diagnosis in self._diagnoses:
            if diagnosis not in self._diagnosis_to_findings:
                self._diagnosis_to_findings[diagnosis] = {}
        
        self._is_built = True
        
        logger.info(f"DataRegistry built: {self.num_findings} findings, {self.num_diagnoses} diagnoses")
        return self
    
    # ── Data scanning ───────────────────────────────────────────────────
    
    def _scan_tier1_diagnoses(self, data_dir: str) -> Set[str]:
        """Scan Tier 1 directory for diagnosis folder names."""
        diagnoses = set()
        data_path = Path(data_dir)
        
        if not data_path.exists():
            logger.warning(f"Tier 1 data dir does not exist: {data_dir}")
            return diagnoses
        
        for item in data_path.iterdir():
            if item.is_dir() and not item.name.startswith('.'):
                normalized = self._normalize_name(item.name)
                if normalized and normalized != 'unknown':
                    diagnoses.add(normalized)
        
        return diagnoses
    
    def _scan_tier2_data(self, data_dir: str) -> Tuple[Set[str], Set[str]]:
        """Scan Tier 2 reports (JSON and TXT) for diagnoses and findings."""
        diagnoses = set()
        findings = set()
        data_path = Path(data_dir)

        # Look for reports directory, fall back to flat structure
        reports_dir = data_path / 'reports'
        if not reports_dir.exists():
            reports_dir = data_path

        # Collect both .json and .txt report files
        report_files = list(reports_dir.glob("*.json")) + list(reports_dir.glob("*.txt"))

        for report_file in report_files:
            try:
                with open(report_file) as f:
                    report = json.load(f)

                # Extract diagnosis — skip empty strings
                diag = report.get('diagnosis', '')
                if diag and diag.strip():
                    normalized = self._normalize_name(diag)
                    if normalized and normalized != 'unknown':
                        diagnoses.add(normalized)

                assertions = report.get("finding_assertions", [])
                if isinstance(assertions, list) and assertions:
                    for assertion in assertions:
                        if assertion.get("assertion") == "not_mentioned":
                            continue
                        finding_name = assertion.get("finding") or str(
                            assertion.get("concept_id", "")
                        ).split(":", 1)[-1]
                        normalized_f = self._normalize_name(finding_name)
                        if normalized_f:
                            findings.add(normalized_f)
                else:
                    # Legacy compatibility for already-enriched V1 reports.
                    findings_val = report.get('legacy_findings', report.get('findings', {}))
                    if isinstance(findings_val, dict):
                        for finding_name in findings_val.keys():
                            normalized_f = self._normalize_name(finding_name)
                            if normalized_f:
                                findings.add(normalized_f)

            except Exception as e:
                logger.debug(f"Failed to parse {report_file}: {e}")

        return diagnoses, findings
    
    # ── Knowledge Graph queries ─────────────────────────────────────────
    
    def _query_kg_for_all_diagnoses(
        self,
        diagnoses: Set[str],
        use_online_apis: bool = True,
        umls_api_key: Optional[str] = None,
        bioportal_api_key: Optional[str] = None,
        cache_path: Optional[str] = None,
    ) -> Tuple[Set[str], Dict[str, Dict[str, float]]]:
        """
        Query knowledge graphs for ALL diagnoses and collect ALL returned findings.
        
        Returns:
            all_findings: Set of all finding names returned by KGs
            all_mappings: Dict[diagnosis → Dict[finding → confidence]]
        """
        from .medical_knowledge_graph import MedicalKnowledgeGraph
        
        kg = MedicalKnowledgeGraph(
            cache_path=cache_path,
            umls_api_key=umls_api_key,
            bioportal_api_key=bioportal_api_key,
            use_online_apis=use_online_apis,
        )
        
        all_findings: Set[str] = set()
        all_mappings: Dict[str, Dict[str, float]] = {}
        
        for diagnosis in sorted(diagnoses):
            # get_findings_for_diagnosis returns Dict[finding_name → confidence]
            # It queries curated mappings + SNOMED-CT + RadLex
            findings_map = kg.get_findings_for_diagnosis_dynamic(diagnosis)
            
            if findings_map:
                # Only keep findings with non-zero confidence
                filtered = {f: s for f, s in findings_map.items() if s > 0.0}
                all_mappings[diagnosis] = filtered
                all_findings.update(filtered.keys())
                logger.debug(f"  {diagnosis}: {len(filtered)} findings from KG")
            else:
                all_mappings[diagnosis] = {}
                logger.warning(f"  {diagnosis}: no findings returned from KG")
        
        return all_findings, all_mappings
    
    # ── Soft label generation ───────────────────────────────────────────
    
    def get_soft_labels(
        self,
        diagnosis: str,
        incidental_finding_prob: float = 0.1,
        absent_finding_weight: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate soft finding labels for a diagnosis using KG mappings.
        
        Args:
            diagnosis: Diagnosis name
            incidental_finding_prob: Base probability for unrelated findings
            absent_finding_weight: Confidence weight for absent findings
            
        Returns:
            labels: (num_findings,) array of probabilities [0, 1]
            weights: (num_findings,) array of confidence weights [0, 1]
        """
        if not self._is_built:
            raise RuntimeError("DataRegistry not built. Call build_from_data() first.")
        
        normalized = self._normalize_name(diagnosis)
        labels = np.full(self.num_findings, incidental_finding_prob, dtype=np.float32)
        weights = np.full(self.num_findings, absent_finding_weight, dtype=np.float32)
        
        mappings = self._diagnosis_to_findings.get(normalized, {})
        
        for finding, score in mappings.items():
            if finding in self._finding_to_index:
                idx = self._finding_to_index[finding]
                labels[idx] = score
                weights[idx] = 0.3 + 0.7 * score  # Higher confidence for associated findings
        
        return labels, weights
    
    def get_diagnosis_index(self, diagnosis: str) -> int:
        """Get index for a diagnosis with safe fallback handling."""
        normalized = self._normalize_name(diagnosis)
        if normalized in self._diagnosis_to_index:
            return self._diagnosis_to_index[normalized]

        # Prefer explicit fallback classes if they exist in the registry.
        for fallback_label in ("other", "unknown"):
            if fallback_label in self._diagnosis_to_index:
                return self._diagnosis_to_index[fallback_label]

        # Legacy behavior fallback.
        return self.num_diagnoses - 1
    
    def get_finding_index(self, finding: str) -> Optional[int]:
        """Get index for a finding. Returns None if unknown."""
        normalized = self._normalize_name(finding)
        return self._finding_to_index.get(normalized)
    
    def extract_hard_labels(self, findings_dict: Dict[str, Any]) -> np.ndarray:
        """
        Convert a findings dict (from Tier 2 JSON) to binary label array.
        
        Args:
            findings_dict: {finding_name: bool/int, ...}
            
        Returns:
            Binary labels array of shape (num_findings,)
        """
        labels = np.zeros(self.num_findings, dtype=np.float32)
        
        for finding, present in findings_dict.items():
            normalized = self._normalize_name(finding)
            if normalized in self._finding_to_index:
                idx = self._finding_to_index[normalized]
                labels[idx] = 1.0 if present else 0.0
        
        return labels
    
    # ── Incremental merge ──────────────────────────────────────────────

    def merge(self, other: 'DataRegistry') -> 'DataRegistry':
        """
        Merge another registry into this one for incremental training.

        Preserves all existing indices (findings and diagnoses keep their
        positions). New entries from `other` are appended at the end.
        Diagnosis-to-findings mappings are merged with max-confidence.

        Returns self for chaining.
        """
        if not self._is_built or not other._is_built:
            raise RuntimeError("Both registries must be built before merging.")

        new_findings = [f for f in other._findings if f not in self._finding_to_index]
        new_diagnoses = [d for d in other._diagnoses if d not in self._diagnosis_to_index]

        for f in new_findings:
            idx = len(self._findings)
            self._findings.append(f)
            self._finding_to_index[f] = idx
            self._index_to_finding[idx] = f

        for d in new_diagnoses:
            idx = len(self._diagnoses)
            self._diagnoses.append(d)
            self._diagnosis_to_index[d] = idx
            self._index_to_diagnosis[idx] = d

        for diagnosis, findings_map in other._diagnosis_to_findings.items():
            existing = self._diagnosis_to_findings.get(diagnosis, {})
            for finding, score in findings_map.items():
                if finding in self._finding_to_index:
                    existing[finding] = max(existing.get(finding, 0), score)
            self._diagnosis_to_findings[diagnosis] = existing

        for diagnosis in self._diagnoses:
            self._diagnosis_to_findings.setdefault(diagnosis, {})

        logger.info(
            f"Registry merge: +{len(new_findings)} findings, +{len(new_diagnoses)} diagnoses "
            f"→ {self.num_findings} findings, {self.num_diagnoses} diagnoses total"
        )
        return self

    # ── Serialization ───────────────────────────────────────────────────
    
    def to_dict(self) -> dict:
        """Serialize registry state to a plain dict (for embedding in checkpoints)."""
        if not self._is_built:
            raise RuntimeError("Cannot serialize unbuilt registry.")
        return {
            'version': 2,
            'findings': self._findings,
            'diagnoses': self._diagnoses,
            'diagnosis_to_findings': self._diagnosis_to_findings,
        }
    
    def save(self, path: str) -> None:
        """Save registry to JSON file."""
        data = self.to_dict()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        logger.info(f"DataRegistry saved to {path} ({self.num_findings} findings, {self.num_diagnoses} diagnoses)")
    
    @classmethod
    def from_dict(cls, data: dict) -> 'DataRegistry':
        """Restore registry from a plain dict (e.g. from a checkpoint)."""
        registry = cls()
        registry._findings = data['findings']
        registry._diagnoses = data['diagnoses']
        registry._diagnosis_to_findings = data['diagnosis_to_findings']
        
        registry._finding_to_index = {f: i for i, f in enumerate(registry._findings)}
        registry._index_to_finding = {i: f for i, f in enumerate(registry._findings)}
        registry._diagnosis_to_index = {d: i for i, d in enumerate(registry._diagnoses)}
        registry._index_to_diagnosis = {i: d for i, d in enumerate(registry._diagnoses)}
        
        registry._is_built = True
        return registry
    
    @classmethod
    def load(cls, path: str) -> 'DataRegistry':
        """Load registry from JSON file."""
        with open(path) as f:
            data = json.load(f)
        
        registry = cls.from_dict(data)
        logger.info(f"DataRegistry loaded from {path} ({registry.num_findings} findings, {registry.num_diagnoses} diagnoses)")
        return registry
    
    # ── Utilities ───────────────────────────────────────────────────────
    
    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize a finding or diagnosis name."""
        if not name:
            return ''
        normalized = name.lower().strip()
        normalized = normalized.replace(" ", "_").replace("-", "_")
        # Handle common aliases
        aliases = {
            "lung_adenocarcinoma": "adenocarcinoma",
            "nsclc_adenocarcinoma": "adenocarcinoma",
            "squamous_cell": "squamous_cell_carcinoma",
            "scc": "squamous_cell_carcinoma",
            "sclc": "small_cell_lung_cancer",
            "small_cell": "small_cell_lung_cancer",
            "tb": "tuberculosis",
            "pulmonary_tuberculosis": "tuberculosis",
            "corona": "covid19",
            "coronavirus": "covid19",
            "covid": "covid19",
            "ipf": "pulmonary_fibrosis",
            "idiopathic_pulmonary_fibrosis": "pulmonary_fibrosis",
            "interstitial_lung_disease": "pulmonary_fibrosis",
            "ild": "pulmonary_fibrosis",
            "chronic_obstructive_pulmonary_disease": "copd",
            "pe": "pulmonary_embolism",
            "healthy": "normal",
            "no_finding": "normal",
            "no_findings": "normal",
            # Common typos and phrase extractions
            "sarcodosis": "sarcoidosis",
            "sarcodosis_should_be_considered": "sarcoidosis",
            "small_airway_disease_with_air_trapping": "small_airway_disease",
            "the_thoracic_aorta_and_the_great": "aortic_aneurysm",
            "the_thoracic_aorta_and_the_great_vessels": "aortic_aneurysm",
            "the_laryngeal_air_column": "normal",
            "inflammtory_process": "inflammatory_process",
            "inflammatory_process": "pneumonia",  # Generic inflammation → pneumonia
        }
        return aliases.get(normalized, normalized)
    
    def summary(self) -> str:
        """Get a human-readable summary of the registry."""
        if not self._is_built:
            return "DataRegistry: not built"
        
        lines = [
            f"DataRegistry: {self.num_findings} findings, {self.num_diagnoses} diagnoses",
            f"",
            f"Diagnoses:",
        ]
        for d in self._diagnoses:
            mappings = self._diagnosis_to_findings.get(d, {})
            n = len(mappings)
            top = sorted(mappings.items(), key=lambda x: -x[1])[:3]
            top_str = ", ".join(f"{f}({s:.2f})" for f, s in top)
            lines.append(f"  {d}: {n} findings [{top_str}{'...' if n > 3 else ''}]")
        
        lines.append(f"")
        lines.append(f"Findings: {', '.join(self._findings)}")
        
        return "\n".join(lines)
    
    def __repr__(self) -> str:
        if self._is_built:
            return f"DataRegistry(findings={self.num_findings}, diagnoses={self.num_diagnoses})"
        return "DataRegistry(not built)"
