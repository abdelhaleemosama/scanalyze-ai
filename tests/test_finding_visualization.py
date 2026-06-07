"""Integrity contracts for required per-finding visualization."""

from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn

from inference.explainability import (
    AttributionThresholdPolicy,
    PatchFindingGradCAMPlusPlus,
    extract_hysteresis_regions,
    frame_of_reference_compatible,
    project_points_to_raw_slice,
    slice_plane_tolerances,
    stitch_patch_heatmaps,
)
from inference.predictor import Predictor


def _patch(patch_id, start, end):
    return {
        "patch_id": patch_id,
        "series_id": "series-a",
        "start_dhw": list(start),
        "valid_end_dhw": list(end),
    }


def _slice(z, frame="frame-a"):
    return {
        "path": f"slice-{z}.dcm",
        "sop_instance_uid": f"sop-{z}",
        "series_instance_uid": "series-a",
        "frame_of_reference_uid": frame,
        "image_position_patient": [0.0, 0.0, float(z)],
        "image_orientation_patient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "pixel_spacing": [1.0, 1.0],
        "slice_thickness": 1.0,
        "rows": 8,
        "columns": 8,
    }


def test_overlapping_patch_stitching_is_complete_deterministic_and_seam_free():
    patches = [
        _patch("patch-1", (0, 0, 0), (3, 3, 3)),
        _patch("patch-2", (1, 0, 0), (4, 3, 3)),
    ]
    heatmaps = [
        np.ones((3, 3, 3), dtype=np.float32),
        np.ones((3, 3, 3), dtype=np.float32),
    ]

    first = stitch_patch_heatmaps(heatmaps, patches, {"series-a": (4, 3, 3)})
    second = stitch_patch_heatmaps(heatmaps, patches, {"series-a": (4, 3, 3)})

    assert first["series-a"]["coverage_fraction"] == 1.0
    assert np.array_equal(first["series-a"]["heatmap"], second["series-a"]["heatmap"])
    assert np.all(first["series-a"]["heatmap"] == 1.0)
    assert first["series-a"]["patch_ids"] == ["patch-1", "patch-2"]


def test_hysteresis_keeps_diffuse_boundary_region_and_rejects_unseeded_region():
    heatmap = np.zeros((4, 4, 4), dtype=np.float32)
    heatmap[0, 0, 0] = 0.9
    heatmap[0, 0, 1:4] = 0.4
    heatmap[3, 3, 2:4] = 0.5
    policy = AttributionThresholdPolicy(
        seed_threshold=0.8,
        continuation_threshold=0.35,
        min_region_voxels=2,
    )

    regions = extract_hysteresis_regions(heatmap, policy)

    assert len(regions) == 1
    assert regions[0]["voxel_count"] == 4
    assert regions[0]["bounds_dhw"]["min"] == [0, 0, 0]
    assert regions[0]["bounds_dhw"]["max"] == [0, 0, 3]


def test_physical_projection_marks_exact_intersecting_slice_only():
    points = np.asarray([[2.0, 3.0, 1.0]], dtype=np.float64)
    scores = np.asarray([0.8], dtype=np.float32)

    attributed = project_points_to_raw_slice(points, scores, _slice(1))
    not_attributed = project_points_to_raw_slice(points, scores, _slice(3))

    assert attributed is not None
    assert attributed[3, 2] == 0.8
    assert not_attributed is None


def test_source_voxel_extent_marks_all_and_only_intersecting_raw_planes():
    points = np.asarray([[2.0, 3.0, 1.5]], dtype=np.float64)
    scores = np.asarray([0.8], dtype=np.float32)
    source_voxel_vectors = np.asarray([
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.5, 0.0, 0.0],
    ])

    assert project_points_to_raw_slice(
        points,
        scores,
        _slice(1),
        source_voxel_vectors=source_voxel_vectors,
    ) is not None
    assert project_points_to_raw_slice(
        points,
        scores,
        _slice(2),
        source_voxel_vectors=source_voxel_vectors,
    ) is not None
    assert project_points_to_raw_slice(
        points,
        scores,
        _slice(3),
        source_voxel_vectors=source_voxel_vectors,
    ) is None


def test_frame_of_reference_compatibility_requires_explicit_exact_match():
    assert frame_of_reference_compatible("frame-a", "frame-a")
    assert not frame_of_reference_compatible("frame-a", "frame-b")
    assert not frame_of_reference_compatible("frame-a", None)


def test_slice_order_and_irregular_spacing_do_not_change_plane_tolerances():
    ordered = [_slice(0), _slice(2), _slice(5)]
    shuffled = [ordered[2], ordered[0], ordered[1]]

    ordered_by_uid = dict(zip(
        [reference["sop_instance_uid"] for reference in ordered],
        slice_plane_tolerances(ordered),
    ))
    shuffled_by_uid = dict(zip(
        [reference["sop_instance_uid"] for reference in shuffled],
        slice_plane_tolerances(shuffled),
    ))

    assert ordered_by_uid == shuffled_by_uid
    assert len(set(ordered_by_uid.values())) == 1


class _TinyFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_patch_feature_maps = None

    def set_visualization_mode(self, enabled):
        if not enabled:
            self.last_patch_feature_maps = None

    def forward(
        self,
        lung_window,
        mediastinum_window,
        series_mask=None,
        patch_series_index=None,
        patch_mask=None,
    ):
        lung = lung_window.reshape(-1, 1, *lung_window.shape[-3:])
        mediastinum = mediastinum_window.reshape(-1, 1, *mediastinum_window.shape[-3:])
        self.last_patch_feature_maps = {"lung": [lung], "mediastinum": [mediastinum]}
        return torch.stack([lung.mean(), mediastinum.mean()]).unsqueeze(0)


class _TinyFindingClassifier(nn.Module):
    def finding_score(self, features, finding_index):
        return features[:, finding_index]


def test_each_finding_targets_only_its_own_differentiable_scalar():
    generator = PatchFindingGradCAMPlusPlus(
        _TinyFeatureExtractor(),
        _TinyFindingClassifier(),
        device="cpu",
    )
    tensors = {
        "lung_window": torch.ones((1, 2, 2, 2, 2)),
        "mediastinum_window": torch.arange(16, dtype=torch.float32).reshape(1, 2, 2, 2, 2),
        "series_mask": torch.ones((1, 1)),
        "patch_series_index": torch.zeros((1, 2), dtype=torch.long),
        "patch_mask": torch.ones((1, 2)),
    }

    lung_target = generator.generate(tensors, finding_index=0, patch_shape=(2, 2, 2))
    mediastinum_target = generator.generate(tensors, finding_index=1, patch_shape=(2, 2, 2))

    assert len(lung_target["patch_heatmaps"]) == 2
    assert len(mediastinum_target["patch_heatmaps"]) == 2
    assert not np.array_equal(
        lung_target["patch_heatmaps"][0],
        mediastinum_target["patch_heatmaps"][0],
    )


class _FailingVisualizationService:
    def generate_case(self, **kwargs):
        raise RuntimeError("render failed")


def test_visualization_failure_does_not_corrupt_text_inference_result():
    predictor = object.__new__(Predictor)
    predictor.visualization_service = _FailingVisualizationService()
    result = {
        "findings": {"items": [{"finding_id": "finding-1"}]},
        "opinion": [{"text": "Atelectasis."}],
        "predicted_diagnosis": "example",
    }
    original = deepcopy(result)

    output = predictor._attach_finding_visualizations(result, {}, visualization_async=False)

    assert output["findings"] == original["findings"]
    assert output["opinion"] == original["opinion"]
    assert output["predicted_diagnosis"] == original["predicted_diagnosis"]
    assert output["finding_visualizations"]["status"] == "failed"
