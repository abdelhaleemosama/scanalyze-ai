"""Models module containing all neural network architectures."""

from .feature_extractor import FeatureExtractor, DualPathCNN
from .radiomics_mlp import NamedRadiomicsEncoder, RadiomicsMLP
from .fusion import LateFusion
from .finding_classifier import FindingClassifier
from .diagnosis_reasoner import DiagnosisReasoner
from .report_generator import OpinionCandidateGenerator, ReportGenerator
from .opinion_pipeline import (
    FindingsGenerator,
    FindingsOnlyOpinionPipeline,
    IndependentConfidenceCalibrator,
    OpinionDeduplicatorRanker,
    OpinionSupportVerifier,
    build_opinion_contract,
    deterministic_scheduled_sampling_choice,
    validate_opinion_contract,
    validate_opinion_tokenizer,
)
from .pretrained import PretrainedArtifactManifest, resolve_pretrained_manifest
from .hierarchical_aggregation import HierarchicalPatchAggregator

__all__ = [
    'FeatureExtractor',
    'DualPathCNN',
    'RadiomicsMLP',
    'NamedRadiomicsEncoder',
    'LateFusion',
    'FindingClassifier',
    'DiagnosisReasoner',
    'ReportGenerator',
    'OpinionCandidateGenerator',
    'FindingsGenerator',
    'FindingsOnlyOpinionPipeline',
    'IndependentConfidenceCalibrator',
    'OpinionDeduplicatorRanker',
    'OpinionSupportVerifier',
    'build_opinion_contract',
    'deterministic_scheduled_sampling_choice',
    'validate_opinion_contract',
    'validate_opinion_tokenizer',
    'PretrainedArtifactManifest',
    'resolve_pretrained_manifest',
    'HierarchicalPatchAggregator',
]
