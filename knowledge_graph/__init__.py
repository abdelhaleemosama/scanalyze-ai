"""Knowledge Graph module for medical ontology integration."""

from .medical_knowledge_graph import MedicalKnowledgeGraph
from .soft_label_generator import SoftLabelGenerator
from .diagnosis_finding_mappings import (
    DIAGNOSIS_TO_FINDINGS,
    FINDING_TO_INDEX,
    DIAGNOSIS_TO_INDEX,
    TARGET_FINDINGS,
    TARGET_DIAGNOSES,
    INDEX_TO_FINDING,
    INDEX_TO_DIAGNOSIS,
)

__all__ = [
    'MedicalKnowledgeGraph',
    'SoftLabelGenerator',
    'DIAGNOSIS_TO_FINDINGS',
    'FINDING_TO_INDEX',
    'DIAGNOSIS_TO_INDEX',
    'TARGET_FINDINGS',
    'TARGET_DIAGNOSES',
    'INDEX_TO_FINDING',
    'INDEX_TO_DIAGNOSIS',
]
