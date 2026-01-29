"""
Soft label generator using medical knowledge graphs.
Generates probabilistic labels with confidence weights for training.
"""

import numpy as np
from typing import Tuple, Dict, Optional
import logging

from .medical_knowledge_graph import MedicalKnowledgeGraph
from .diagnosis_finding_mappings import (
    TARGET_FINDINGS,
    FINDING_TO_INDEX,
    normalize_diagnosis_name,
)

logger = logging.getLogger(__name__)


class SoftLabelGenerator:
    """
    Generate soft (probabilistic) labels for findings based on diagnosis.
    
    Uses medical knowledge graphs to infer which findings are likely
    present for a given diagnosis, along with confidence weights.
    """
    
    def __init__(
        self,
        cache_path: Optional[str] = None,
        use_online_apis: bool = False,
        incidental_finding_prob: float = 0.1,
        absent_finding_weight: float = 0.5,
    ):
        """
        Initialize the soft label generator.
        
        Args:
            cache_path: Path to cache knowledge graph queries
            use_online_apis: Whether to use online knowledge graph APIs
            incidental_finding_prob: Base probability for incidental findings
            absent_finding_weight: Weight for absent findings (uncertainty)
        """
        self.kg = MedicalKnowledgeGraph(
            cache_path=cache_path,
            use_online_apis=use_online_apis,
        )
        self.incidental_finding_prob = incidental_finding_prob
        self.absent_finding_weight = absent_finding_weight
        
        self.target_findings = TARGET_FINDINGS
        self.finding_to_index = FINDING_TO_INDEX
        self.num_findings = len(TARGET_FINDINGS)
    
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
        # Get findings from knowledge graph
        finding_scores = self.kg.get_findings_for_diagnosis(diagnosis)
        
        # Initialize arrays
        labels = np.zeros(self.num_findings, dtype=np.float32)
        weights = np.zeros(self.num_findings, dtype=np.float32)
        
        for finding, score in finding_scores.items():
            if finding in self.finding_to_index:
                idx = self.finding_to_index[finding]
                labels[idx] = score
                # Weight based on confidence: higher for associated findings
                weights[idx] = 0.3 + 0.7 * score
        
        # For findings not associated with this diagnosis
        for i, finding in enumerate(self.target_findings):
            if weights[i] == 0:
                # Small probability of incidental finding
                labels[i] = self.incidental_finding_prob
                # Medium confidence that it's absent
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
        
        # Average positive rate per finding
        finding_rates = {}
        for i, finding in enumerate(self.target_findings):
            finding_rates[finding] = float(labels[:, i].mean())
        
        stats = {
            "num_samples": len(diagnoses),
            "avg_findings_per_sample": float((labels > 0.5).sum(axis=1).mean()),
            "finding_rates": finding_rates,
            "avg_label_confidence": float(weights.mean()),
        }
        
        return stats


class HardLabelExtractor:
    """
    Extract hard labels from fully-labeled data (reports with explicit findings).
    Used for Tier 2 training data.
    """
    
    def __init__(self):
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
            # Normalize finding name
            finding_normalized = finding.lower().replace(" ", "_").replace("-", "_")
            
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
        Uses keyword matching (simplified approach).
        
        Args:
            findings_text: Free-text description of findings
            
        Returns:
            Binary labels array
        """
        labels = np.zeros(self.num_findings, dtype=np.float32)
        text_lower = findings_text.lower()
        
        # Keywords for each finding
        finding_keywords = {
            "nodule": ["nodule", "nodular"],
            "mass": ["mass", "tumor", "lesion"],
            "ground_glass_opacity": ["ground glass", "ground-glass", "ggo"],
            "consolidation": ["consolidation", "consolidated"],
            "pleural_effusion": ["pleural effusion", "effusion"],
            "lymphadenopathy": ["lymphadenopathy", "lymph node", "adenopathy"],
            "cavitation": ["cavitation", "cavity", "cavitary"],
            "calcification": ["calcification", "calcified"],
            "atelectasis": ["atelectasis", "atelectatic"],
            "bronchiectasis": ["bronchiectasis"],
            "emphysema": ["emphysema", "emphysematous"],
            "fibrosis": ["fibrosis", "fibrotic"],
            "honeycombing": ["honeycombing", "honeycomb"],
            "tree_in_bud": ["tree-in-bud", "tree in bud"],
            "air_bronchogram": ["air bronchogram"],
            "pneumothorax": ["pneumothorax"],
            "cardiomegaly": ["cardiomegaly", "enlarged heart"],
            "pericardial_effusion": ["pericardial effusion"],
            "aortic_aneurysm": ["aortic aneurysm", "aneurysm"],
            "pulmonary_embolism": ["pulmonary embolism", "pe ", "emboli"],
            "interlobular_septal_thickening": ["septal thickening", "interlobular"],
            "centrilobular_nodules": ["centrilobular"],
            "peribronchial_thickening": ["peribronchial", "bronchial thickening"],
            "mosaic_attenuation": ["mosaic attenuation", "mosaic pattern"],
            "air_trapping": ["air trapping"],
            "mediastinal_mass": ["mediastinal mass"],
            "hilar_enlargement": ["hilar enlargement", "hilar lymph"],
            "pleural_thickening": ["pleural thickening"],
            "rib_fracture": ["rib fracture", "fractured rib"],
            "spine_lesion": ["spine lesion", "vertebral lesion"],
        }
        
        for finding, keywords in finding_keywords.items():
            if finding in self.finding_to_index:
                idx = self.finding_to_index[finding]
                for keyword in keywords:
                    if keyword in text_lower:
                        labels[idx] = 1.0
                        break
        
        return labels
