"""Contracts for explicit YAML configuration loading."""

from config import get_tier1_kaggle_config
from run import _validate_registry_diagnoses, apply_config_file


def test_explicit_config_overlays_platform_defaults(tmp_path):
    config_path = tmp_path / "training.yaml"
    config_path.write_text(
        "\n".join(
            [
                "data:",
                "  input_mode: patch_case_package",
                "model:",
                "  patch_processing_group_size: 1",
                "tier1:",
                "  batch_size: 1",
                "mixed_precision: false",
            ]
        ),
        encoding="utf-8",
    )

    config = apply_config_file(get_tier1_kaggle_config(), str(config_path))

    assert config.data.input_mode == "patch_case_package"
    assert config.model.patch_processing_group_size == 1
    assert config.tier1.batch_size == 1
    assert config.mixed_precision is False


def test_explicit_config_rejects_unknown_fields(tmp_path):
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("model:\n  unknown_setting: true\n", encoding="utf-8")

    try:
        apply_config_file(get_tier1_kaggle_config(), str(config_path))
    except ValueError as exc:
        assert "model.unknown_setting" in str(exc)
    else:
        raise AssertionError("unknown config fields must fail closed")


def test_registry_rejects_non_diagnosis_descriptor_and_anatomy_labels():
    class Registry:
        diagnoses = ["aspiration", "mild", "pancreas_and_both_supra_renals"]

    try:
        _validate_registry_diagnoses(Registry())
    except ValueError as exc:
        assert "mild" in str(exc)
        assert "pancreas_and_both_supra_renals" in str(exc)
    else:
        raise AssertionError("non-diagnosis labels must fail closed")


def test_registry_allows_supported_diagnosis_labels():
    class Registry:
        diagnoses = ["aspiration", "normal", "old_granulomatous_lung_disease"]

    _validate_registry_diagnoses(Registry())
