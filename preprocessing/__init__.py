"""Preprocessing module for DICOM processing and feature extraction."""

from .dicom_loader import DicomLoader, load_dicom_series
from .windowing import apply_window, apply_lung_window, apply_mediastinum_window
from .volume_processor import VolumeProcessor
from .radiomics_extractor import RadiomicsExtractor
from .preprocessor import Preprocessor, preprocess_case, preprocess_dataset
from .case_package import PatchCasePackageReader, is_case_package, write_case_package
from .patch_planner import PatchPlanConfig, coverage_audit, plan_full_coverage_patches
from .radiomics_schema import (
    RadiomicsNormalizationArtifact,
    RadiomicsRecord,
    build_radiomics_model_contract,
    fit_normalization_from_packages,
    normalization_artifact_contract,
    radiomics_audit,
    radiomics_records_contract,
    resolve_radiomics_normalization_path,
    validate_radiomics_model_contract,
)

__all__ = [
    'DicomLoader',
    'load_dicom_series',
    'apply_window',
    'apply_lung_window', 
    'apply_mediastinum_window',
    'VolumeProcessor',
    'RadiomicsExtractor',
    'Preprocessor',
    'preprocess_case',
    'preprocess_dataset',
    'PatchCasePackageReader',
    'is_case_package',
    'write_case_package',
    'PatchPlanConfig',
    'coverage_audit',
    'plan_full_coverage_patches',
    'RadiomicsNormalizationArtifact',
    'RadiomicsRecord',
    'build_radiomics_model_contract',
    'fit_normalization_from_packages',
    'normalization_artifact_contract',
    'radiomics_audit',
    'radiomics_records_contract',
    'resolve_radiomics_normalization_path',
    'validate_radiomics_model_contract',
]
