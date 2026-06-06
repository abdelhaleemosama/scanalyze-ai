"""Contracts for schema-addressed optional radiomics."""

import json

import numpy as np
import pytest
import torch

from models.feature_extractor import FeatureExtractor
from models.radiomics_mlp import NamedRadiomicsEncoder
from preprocessing.radiomics_extractor import RadiomicsExtractor
from preprocessing.radiomics_schema import (
    RadiomicsNormalizationArtifact,
    RadiomicsRecord,
    build_radiomics_model_contract,
    model_arrays_from_records,
    radiomics_audit,
    read_radiomics_records,
    validate_radiomics_model_contract,
)


def _record(value, availability="available", quality="passed", feature="mean"):
    return RadiomicsRecord(
        series_id="series-a",
        anatomy_id="totalsegmentator:lung_upper_lobe_left",
        feature_id=f"pyradiomics:{feature}",
        value=value,
        availability=availability,
        quality_status=quality,
        extraction_config_hash="0" * 64,
    )


def test_feature_order_does_not_change_semantic_arrays():
    records = [_record(1.0, feature="mean"), _record(2.0, feature="variance")]
    forward = model_arrays_from_records(records, 128, 32)
    reverse = model_arrays_from_records(list(reversed(records)), 128, 32)
    for key in forward:
        assert np.array_equal(forward[key], reverse[key])


def test_measured_zero_and_missing_are_distinct():
    measured = model_arrays_from_records([_record(0.0)], 128, 32)
    missing = model_arrays_from_records([
        _record(None, availability="unavailable", quality="mask_unavailable")
    ], 128, 32)
    assert measured["values"][0] == missing["values"][0] == 0.0
    assert measured["availability"][0] != missing["availability"][0]
    audit = radiomics_audit([_record(0.0), _record(
        None, availability="unavailable", quality="mask_unavailable"
    )])
    feature_counts = audit["feature_missingness"][
        "totalsegmentator:lung_upper_lobe_left|pyradiomics:mean"
    ]
    assert feature_counts["available_count"] == 1
    assert feature_counts["unavailable_count"] == 1

    encoder = NamedRadiomicsEncoder(
        output_dim=8, token_dim=8, feature_buckets=128, anatomy_buckets=32
    ).eval()

    def encode(arrays):
        tensors = [
            torch.from_numpy(arrays[key]).unsqueeze(0)
            for key in ("feature_ids", "anatomy_ids", "values", "availability", "quality", "mask")
        ]
        return encoder(*tensors)[0]

    assert not torch.allclose(encode(measured), encode(missing))


def test_normalization_can_only_fit_train_and_round_trips(tmp_path):
    with pytest.raises(ValueError):
        RadiomicsNormalizationArtifact.fit([_record(1.0)], split_name="validation")
    artifact = RadiomicsNormalizationArtifact.fit(
        [_record(1.0), _record(3.0)], split_name="train"
    )
    path = tmp_path / "normalization.json"
    artifact.save(path)
    loaded = RadiomicsNormalizationArtifact.load(path)
    assert loaded.normalize(_record(2.0)) == pytest.approx(0.0)
    assert tuple(loaded.source_package_ids) == ()
    assert tuple(loaded.extraction_config_hashes) == ("0" * 64,)


def test_unknown_schema_is_rejected(tmp_path):
    path = tmp_path / "radiomics.json"
    path.write_text(json.dumps({
        "schema_name": "unknown",
        "schema_version": "1.0.0",
        "records": [],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported radiomics schema"):
        read_radiomics_records(path)


def test_changed_normalization_artifact_is_rejected(tmp_path):
    path = tmp_path / "normalization.json"
    RadiomicsNormalizationArtifact.fit([_record(1.0)]).save(path)
    contract = build_radiomics_model_contract(path, 128, 32, "image_plus_radiomics")
    RadiomicsNormalizationArtifact.fit([_record(2.0)]).save(path)
    with pytest.raises(ValueError, match="contract mismatch"):
        validate_radiomics_model_contract(
            contract, "patch_case_package", path, 128, 32, "image_plus_radiomics"
        )
    with pytest.raises(ValueError, match="contract mismatch"):
        validate_radiomics_model_contract(
            build_radiomics_model_contract(path, 128, 32, "image_plus_radiomics"),
            "patch_case_package",
            path,
            128,
            32,
            "radiomics_only",
        )


def test_failed_serious_extraction_is_explicit(monkeypatch):
    import preprocessing.radiomics_extractor as module

    monkeypatch.setattr(module, "HAS_TOTALSEG", False)
    extractor = RadiomicsExtractor()
    records = extractor.extract_named(
        "series-a",
        np.zeros((4, 4, 4), dtype=np.float32),
        (1.0, 1.0, 1.0),
        representative_acquisition=True,
    )
    assert records
    assert all(record.availability == "unavailable" for record in records)
    assert all(record.quality_status == "mask_unavailable" for record in records)


def test_image_only_matches_all_unavailable_named_evidence():
    model = FeatureExtractor(
        backbone="resnet18",
        initialization_mode="random_init_for_ablation",
        cnn_output_dim=1024,
        radiomics_input_dim=3,
        radiomics_hidden_dim=4,
        radiomics_output_dim=8,
        fused_dim=8,
        dropout=0.0,
        patch_processing_group_size=1,
        radiomics_feature_buckets=128,
        radiomics_anatomy_buckets=32,
    ).eval()
    lung = torch.zeros(1, 1, 16, 32, 32)
    mediastinum = torch.zeros_like(lung)
    patch_series = torch.zeros((1, 1), dtype=torch.long)
    patch_mask = torch.ones((1, 1))
    series_mask = torch.ones((1, 1))
    image_only = model(
        lung, mediastinum, None, series_mask, patch_series, patch_mask
    )
    unavailable = model(
        lung,
        mediastinum,
        None,
        series_mask,
        patch_series,
        patch_mask,
        radiomics_feature_ids=torch.ones((1, 1, 1), dtype=torch.long),
        radiomics_anatomy_ids=torch.ones((1, 1, 1), dtype=torch.long),
        radiomics_values=torch.zeros((1, 1, 1)),
        radiomics_availability=torch.zeros((1, 1, 1), dtype=torch.long),
        radiomics_quality=torch.ones((1, 1, 1), dtype=torch.long),
        radiomics_mask=torch.ones((1, 1, 1)),
    )
    assert torch.allclose(image_only, unavailable)
