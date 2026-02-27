"""
Soft label generator using medical knowledge graphs.
Generates probabilistic labels with confidence weights for training.

Supports two modes:
1. Registry-based (preferred): Uses DataRegistry for dynamic findings/diagnoses
2. Legacy fallback: Uses hardcoded TARGET_FINDINGS for backward compatibility
"""

import numpy as np
from typing import Tuple, Dict, Optional, List, TYPE_CHECKING
import logging

from .medical_knowledge_graph import MedicalKnowledgeGraph
from .diagnosis_finding_mappings import (
    TARGET_FINDINGS,
    FINDING_TO_INDEX,
    normalize_diagnosis_name,
)

if TYPE_CHECKING:
    from .data_registry import DataRegistry

logger = logging.getLogger(__name__)


class SoftLabelGenerator:
    """
    Generate soft (probabilistic) labels for findings based on diagnosis.
    
    Uses medical knowledge graphs to infer which findings are likely
    present for a given diagnosis, along with confidence weights.
    
    Can work in two modes:
    - With a DataRegistry (dynamic, preferred): Pass registry= to __init__
    - Without (legacy fallback): Uses hardcoded TARGET_FINDINGS list
    """
    
    def __init__(
        self,
        registry: Optional['DataRegistry'] = None,
        cache_path: Optional[str] = None,
        use_online_apis: bool = False,
        incidental_finding_prob: float = 0.1,
        absent_finding_weight: float = 0.5,
    ):
        """
        Initialize the soft label generator.
        
        Args:
            registry: DataRegistry instance (preferred). If provided, uses dynamic
                      findings/diagnoses from data + KG discovery.
            cache_path: Path to cache knowledge graph queries
            use_online_apis: Whether to use online knowledge graph APIs
            incidental_finding_prob: Base probability for incidental findings
            absent_finding_weight: Weight for absent findings (uncertainty)
        """
        self.registry = registry
        self.incidental_finding_prob = incidental_finding_prob
        self.absent_finding_weight = absent_finding_weight
        
        if registry is not None:
            # Dynamic mode: use registry
            self.target_findings = registry.findings
            self.finding_to_index = registry.finding_to_index
            self.num_findings = registry.num_findings
            self.kg = None  # Not needed — registry has all mappings
            logger.info(f"SoftLabelGenerator: using DataRegistry ({self.num_findings} findings)")
        else:
            # Legacy fallback mode: use hardcoded lists + KG queries
            self.kg = MedicalKnowledgeGraph(
                cache_path=cache_path,
                use_online_apis=use_online_apis,
            )
            self.target_findings = TARGET_FINDINGS
            self.finding_to_index = FINDING_TO_INDEX
            self.num_findings = len(TARGET_FINDINGS)
            logger.info(f"SoftLabelGenerator: legacy mode ({self.num_findings} curated findings)")
    
    def generate_soft_labels(
        self,
        diagnosis: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate soft labels with confidence weights for a diagnosis.
        
        Args:
            diagnosis: The diagnosis name
            
        Returns:
            labels: numpy array of shape (num_findings,) with probabilities [0, 1]
            weights: numpy array of shape (num_findings,) with confidence weights [0, 1]
        """
        if self.registry is not None:
            # Use DataRegistry mappings
            return self.registry.get_soft_labels(
                diagnosis,
                incidental_finding_prob=self.incidental_finding_prob,
                absent_finding_weight=self.absent_finding_weight,
            )
        
        # Legacy path: query KG directly
        finding_scores = self.kg.get_findings_for_diagnosis(diagnosis)
        
        labels = np.zeros(self.num_findings, dtype=np.float32)
        weights = np.zeros(self.num_findings, dtype=np.float32)
        
        for finding, score in finding_scores.items():
            if finding in self.finding_to_index:
                idx = self.finding_to_index[finding]
                labels[idx] = score
                weights[idx] = 0.3 + 0.7 * score
        
        for i, finding in enumerate(self.target_findings):
            if weights[i] == 0:
                labels[i] = self.incidental_finding_prob
                weights[i] = self.absent_finding_weight
        
        return labels, weights
    
    def generate_hard_labels(
        self,
        diagnosis: str,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Generate hard (binary) labels using a confidence threshold.
        
        Args:
            diagnosis: The diagnosis name
            threshold: Probability threshold for positive label
            
        Returns:
            Binary labels array of shape (num_findings,)
        """
        soft_labels, _ = self.generate_soft_labels(diagnosis)
        return (soft_labels >= threshold).astype(np.float32)
    
    def generate_batch_labels(
        self,
        diagnoses: list,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate soft labels for a batch of diagnoses.
        
        Args:
            diagnoses: List of diagnosis names
            
        Returns:
            labels: numpy array of shape (batch_size, num_findings)
            weights: numpy array of shape (batch_size, num_findings)
        """
        batch_size = len(diagnoses)
        labels = np.zeros((batch_size, self.num_findings), dtype=np.float32)
        weights = np.zeros((batch_size, self.num_findings), dtype=np.float32)
        
        for i, diagnosis in enumerate(diagnoses):
            labels[i], weights[i] = self.generate_soft_labels(diagnosis)
        
        return labels, weights
    
    def get_expected_findings(
        self,
        diagnosis: str,
        threshold: float = 0.3,
    ) -> list:
        """
        Get list of expected findings for a diagnosis.
        
        Args:
            diagnosis: The diagnosis name
            threshold: Minimum probability threshold
            
        Returns:
            List of finding names expected for this diagnosis
        """
        if self.registry is not None:
            mappings = self.registry.diagnosis_to_findings.get(
                normalize_diagnosis_name(diagnosis), {}
            )
            return [f for f, s in mappings.items() if s >= threshold]
        
        finding_scores = self.kg.get_findings_for_diagnosis(diagnosis)
        return [f for f, s in finding_scores.items() if s >= threshold]
    
    def compute_label_statistics(self, diagnoses: list) -> Dict[str, float]:
        """
        Compute statistics about the soft labels for a dataset.
        
        Args:
            diagnoses: List of all diagnoses in the dataset
            
        Returns:
            Dictionary with statistics
        """
        labels, weights = self.generate_batch_labels(diagnoses)
        
        finding_rates = {}
        for i, finding in enumerate(self.target_findings):
            finding_rates[finding] = float(labels[:, i].mean())
        
        stats = {
            "num_samples": len(diagnoses),
            "num_findings": self.num_findings,
            "avg_findings_per_sample": float((labels > 0.5).sum(axis=1).mean()),
            "finding_rates": finding_rates,
            "avg_label_confidence": float(weights.mean()),
        }
        
        return stats


class HardLabelExtractor:
    """
    Extract hard labels from fully-labeled data (reports with explicit findings).
    Used for Tier 2 training data.
    
    Supports two modes:
    - With a DataRegistry: Dynamic findings from data + KG
    - Without (legacy): Uses hardcoded TARGET_FINDINGS list
    """
    
    def __init__(self, registry: Optional['DataRegistry'] = None):
        if registry is not None:
            self.target_findings = registry.findings
            self.finding_to_index = registry.finding_to_index
            self.num_findings = registry.num_findings
        else:
            self.target_findings = TARGET_FINDINGS
            self.finding_to_index = FINDING_TO_INDEX
            self.num_findings = len(TARGET_FINDINGS)
    
    def extract_labels(
        self,
        findings_dict: Dict[str, bool],
    ) -> np.ndarray:
        """
        Convert a findings dictionary to binary labels array.
        
        Args:
            findings_dict: Dictionary mapping finding names to bool/int
            
        Returns:
            Binary labels array of shape (num_findings,)
        """
        labels = np.zeros(self.num_findings, dtype=np.float32)
        
        for finding, present in findings_dict.items():
            finding_normalized = finding.lower().strip().replace(" ", "_").replace("-", "_")
            
            if finding_normalized in self.finding_to_index:
                idx = self.finding_to_index[finding_normalized]
                labels[idx] = 1.0 if present else 0.0
        
        return labels
    
    def extract_labels_from_text(
        self,
        findings_text: str,
    ) -> np.ndarray:
        """
        Extract labels from free-text findings description.
        Uses keyword matching against all known findings (from registry or curated).
        
        Args:
            findings_text: Free-text description of findings
            
        Returns:
            Binary labels array
        """
        labels = np.zeros(self.num_findings, dtype=np.float32)
        text_lower = findings_text.lower()
        
        # For each known finding, check if its name (or common variants) appear in text
        for finding in self.target_findings:
            if finding in self.finding_to_index:
                idx = self.finding_to_index[finding]
                # Check the finding name itself (with underscores replaced by spaces)
                finding_text = finding.replace("_", " ")
                if finding_text in text_lower:
                    labels[idx] = 1.0
                    continue
                # Check the raw finding name
                if finding in text_lower:
                    labels[idx] = 1.0
                    continue
                # Check additional common keywords from curated list
                extra_keywords = _FINDING_KEYWORDS.get(finding, [])
                for keyword in extra_keywords:
                    if keyword in text_lower:
                        labels[idx] = 1.0
                        break
        
        return labels


# Additional keywords for text extraction (supplements the finding name itself)
_FINDING_KEYWORDS: Dict[str, List[str]] = {
    "nodule": ["nodular"],
    "mass": ["tumor", "lesion"],
    "ground_glass_opacity": ["ground-glass", "ggo"],
    "consolidation": ["consolidated"],
    "pleural_effusion": ["effusion"],
    "lymphadenopathy": ["lymph node", "adenopathy"],
    "cavitation": ["cavity", "cavitary"],
    "calcification": ["calcified"],
    "atelectasis": ["atelectatic"],
    "emphysema": ["emphysematous"],
    "fibrosis": ["fibrotic"],
    "honeycombing": ["honeycomb"],
    "tree_in_bud": ["tree-in-bud"],
    "cardiomegaly": ["enlarged heart"],
    "pulmonary_embolism": ["pe ", "emboli"],
    "interlobular_septal_thickening": ["septal thickening", "interlobular"],
    "centrilobular_nodules": ["centrilobular"],
    "peribronchial_thickening": ["peribronchial", "bronchial thickening"],
    "mosaic_attenuation": ["mosaic pattern"],
    "hilar_enlargement": ["hilar lymph"],
    "rib_fracture": ["fractured rib"],
    "spine_lesion": ["vertebral lesion"],
}
