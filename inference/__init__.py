"""Inference module for model deployment."""

from .predictor import Predictor, load_model_for_inference
from .interpreter import GradCAM3D, interpret_predictions
from .explainability import (
    AttributionThresholdPolicy,
    FindingVisualizationService,
    PatchFindingGradCAMPlusPlus,
    extract_hysteresis_regions,
    frame_of_reference_compatible,
    project_points_to_raw_slice,
    slice_plane_tolerances,
    stitch_patch_heatmaps,
)

__all__ = [
    'Predictor',
    'load_model_for_inference',
    'GradCAM3D',
    'interpret_predictions',
    'AttributionThresholdPolicy',
    'FindingVisualizationService',
    'PatchFindingGradCAMPlusPlus',
    'extract_hysteresis_regions',
    'frame_of_reference_compatible',
    'project_points_to_raw_slice',
    'slice_plane_tolerances',
    'stitch_patch_heatmaps',
]
