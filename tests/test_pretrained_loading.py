"""Contract tests for strict pretrained artifact loading."""

import hashlib
import json

import pytest
import torch
import torch.nn as nn

from models.pretrained import (
    MEDICALNET_RESNET50_ARCHITECTURE,
    PretrainedArtifactManifest,
    load_verified_pretrained,
    resolve_pretrained_manifest,
)


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(1, 2, kernel_size=1)
        self.bn = nn.BatchNorm3d(2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Linear(2, 1)

    def forward_features(self, values):
        return self.pool(self.bn(self.conv(values))).flatten(1)


def _write_artifact(tmp_path, state_dict, **overrides):
    artifact_path = tmp_path / "weights.pth"
    torch.save({"state_dict": state_dict}, artifact_path)
    checksum = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    manifest_data = {
        "source": "unit-test",
        "reference": "https://example.invalid/reference",
        "license": "test-only",
        "architecture": MEDICALNET_RESNET50_ARCHITECTURE,
        "artifact_path": artifact_path.name,
        "sha256": checksum,
        "expected_keys": sorted(state_dict),
        "minimum_required_coverage": 1.0,
    }
    manifest_data.update(overrides)
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_data), encoding="utf-8")
    return manifest_path


def test_missing_artifact_fails(tmp_path):
    manifest = PretrainedArtifactManifest(
        source="test",
        reference="test",
        license="test",
        architecture=MEDICALNET_RESNET50_ARCHITECTURE,
        artifact_path=str(tmp_path / "missing.pth"),
        sha256="0" * 64,
        expected_keys=["conv.weight"],
    )
    with pytest.raises(FileNotFoundError):
        load_verified_pretrained(TinyBackbone(), manifest, "resnet50")


def test_wrong_checksum_and_architecture_fail(tmp_path):
    state = TinyBackbone().state_dict()
    manifest = PretrainedArtifactManifest.load(str(_write_artifact(tmp_path, state)))
    wrong_checksum = PretrainedArtifactManifest(
        **{**manifest.to_dict(), "sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_verified_pretrained(TinyBackbone(), wrong_checksum, "resnet50")
    with pytest.raises(ValueError, match="requires resnet50"):
        load_verified_pretrained(TinyBackbone(), manifest, "resnet18")


def test_insufficient_coverage_fails(tmp_path):
    state = {"conv.weight": TinyBackbone().state_dict()["conv.weight"]}
    manifest = PretrainedArtifactManifest.load(str(_write_artifact(tmp_path, state)))
    with pytest.raises(ValueError, match="Insufficient pretrained backbone coverage"):
        load_verified_pretrained(TinyBackbone(), manifest, "resnet50")


def test_allowed_head_keys_and_repeatable_fresh_models(tmp_path):
    source = TinyBackbone().state_dict()
    source["classifier.extra"] = torch.ones(1)
    manifest = PretrainedArtifactManifest.load(str(_write_artifact(tmp_path, source)))
    first = TinyBackbone()
    second = TinyBackbone()

    first_report = load_verified_pretrained(first, manifest, "resnet50")
    second_report = load_verified_pretrained(second, manifest, "resnet50")

    assert first_report["required_parameter_coverage"] == 1.0
    assert first_report["allowed_unexpected_artifact_keys"] == ["classifier.extra"]
    assert (
        first_report["verification"]["feature_sha256"]
        == second_report["verification"]["feature_sha256"]
    )


def test_random_initialization_must_be_explicit():
    assert resolve_pretrained_manifest("random_init_for_ablation", None) is None
    with pytest.raises(ValueError):
        resolve_pretrained_manifest("verified_pretrained", None)
    with pytest.raises(ValueError):
        resolve_pretrained_manifest("random_init_for_ablation", "manifest.json")
