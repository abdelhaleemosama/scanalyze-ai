"""Contracts for complete physical patch coverage and masked aggregation."""

import json

import numpy as np
import pytest
import torch

from data.datasets import case_package_collate
from models.hierarchical_aggregation import HierarchicalPatchAggregator
from preprocessing.case_package import PatchCasePackageReader, is_case_package, write_case_package
from preprocessing.patch_planner import (
    PatchPlanConfig,
    coverage_audit,
    plan_full_coverage_patches,
    read_padded_patch,
)
from preprocessing.radiomics_schema import RadiomicsRecord


def test_patch_union_covers_every_edge_voxel():
    shape = (11, 13, 17)
    config = PatchPlanConfig(
        patch_shape_dhw=(6, 7, 8),
        overlap_dhw=(2, 3, 3),
    )
    patches = plan_full_coverage_patches("series-a", shape, config)
    audit = coverage_audit(shape, patches)
    assert audit["coverage_fraction"] == 1.0
    assert audit["uncovered_voxels"] == 0
    starts = {tuple(patch["start_dhw"]) for patch in patches}
    assert (0, 0, 0) in starts
    assert (5, 6, 9) in starts


def test_patch_physical_bounds_and_lazy_read_match_direct_slice():
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    affine = np.diag([2.0, 3.0, 4.0, 1.0])
    config = PatchPlanConfig(
        patch_shape_dhw=(4, 4, 4),
        overlap_dhw=(1, 1, 1),
    )
    patch = plan_full_coverage_patches(
        "series-a",
        volume.shape,
        config,
        normalized_dhw_to_patient_affine=affine,
    )[-1]
    lazy = read_padded_patch(volume, patch, config.patch_shape_dhw)
    start = patch["start_dhw"]
    end = patch["valid_end_dhw"]
    direct = volume[tuple(slice(s, e) for s, e in zip(start, end))]
    assert np.array_equal(lazy[tuple(slice(0, size) for size in direct.shape)], direct)
    assert patch["physical_bounds"] is not None


def test_case_package_is_atomic_and_lazy(tmp_path):
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    (incomplete / "case_manifest.json").write_text("{}", encoding="utf-8")
    assert not is_case_package(incomplete)

    package = tmp_path / "case-a"
    volume = np.arange(6 * 7 * 8, dtype=np.float32).reshape(6, 7, 8)
    write_case_package(
        package,
        "case-a",
        [{
            "series_id": "series-a",
            "lung_window": volume,
            "mediastinum_window": volume + 1,
            "radiomics_records": [RadiomicsRecord(
                series_id="series-a",
                anatomy_id="totalsegmentator:lung_upper_lobe_left",
                feature_id="pyradiomics:original_firstorder_Mean",
                value=0.0,
                availability="available",
                quality_status="passed",
                extraction_config_hash="0" * 64,
            )],
            "target_spacing_dhw": (1.0, 1.0, 1.0),
            "transform": {},
            "source_slice_references": [
                {"path": f"slice-{index}.dcm", "sop_instance_uid": f"sop-{index}"}
                for index in range(6)
            ],
        }],
        PatchPlanConfig((4, 4, 4), (1, 1, 1)),
    )
    assert is_case_package(package)
    reader = PatchCasePackageReader(package)
    inputs = reader.read_all_model_inputs()
    assert inputs["patch_mask"].sum() == len(reader.patch_index["patches"])
    slice_records = reader.map_attribution_to_source_slices(
        [reader.patch_index["patches"][0]["patch_id"]]
    )
    assert any(item["has_attribution"] for item in slice_records)
    assert any(not item["has_attribution"] for item in slice_records)


def test_variable_patch_and_series_counts_collate_without_discarding():
    def item(patches, series):
        return {
            "lung_window": torch.ones((patches, 2, 2, 2)),
            "mediastinum_window": torch.ones((patches, 2, 2, 2)),
            "radiomics_feature_ids": torch.ones((patches, 2), dtype=torch.long),
            "radiomics_anatomy_ids": torch.ones((patches, 2), dtype=torch.long),
            "radiomics_values": torch.ones((patches, 2)),
            "radiomics_availability": torch.ones((patches, 2), dtype=torch.long),
            "radiomics_quality": torch.zeros((patches, 2), dtype=torch.long),
            "radiomics_mask": torch.ones((patches, 2)),
            "patch_mask": torch.ones(patches),
            "patch_series_index": torch.arange(patches) % series,
            "series_mask": torch.ones(series),
            "patch_references": [{} for _ in range(patches)],
            "case_manifest": {},
            "radiomics_records": [],
            "radiomics_audit": {},
            "finding_labels": torch.zeros(2),
            "finding_weights": torch.ones(2),
            "diagnosis_label": torch.tensor(0),
            "case_id": f"case-{patches}",
        }

    output = case_package_collate([item(2, 1), item(5, 3)])
    assert output["patch_mask"].sum().item() == 7
    assert output["series_mask"].sum().item() == 4


def test_masked_aggregation_ignores_padding_and_is_series_order_invariant():
    torch.manual_seed(1)
    aggregator = HierarchicalPatchAggregator(feature_dim=4)
    features = torch.randn(1, 4, 4, requires_grad=True)
    patch_series = torch.tensor([[0, 0, 1, 1]])
    patch_mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.float32)
    series_mask = torch.tensor([[1, 1]], dtype=torch.float32)
    output, attention = aggregator(features, patch_series, patch_mask, series_mask)

    changed_padding = features.detach().clone()
    changed_padding[:, 3] = 1000
    output_changed, _ = aggregator(
        changed_padding, patch_series, patch_mask, series_mask
    )
    assert torch.allclose(output, output_changed)
    assert attention["patch_attention"][0, 3].item() == 0.0
    swapped_series = torch.tensor([[1, 1, 0, 0]])
    output_swapped, _ = aggregator(
        features, swapped_series, patch_mask, series_mask
    )
    assert torch.allclose(output, output_swapped)
    output.sum().backward()
    assert features.grad[0, :3].abs().sum().item() > 0
    assert features.grad[0, 3].abs().sum().item() == 0
