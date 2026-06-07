"""Source contracts for checkpoint-driven inference input routing."""

from pathlib import Path


PREDICTOR_SOURCE = (
    Path(__file__).resolve().parents[1] / "inference" / "predictor.py"
).read_text(encoding="utf-8")


def test_checkpoint_input_mode_controls_runtime_preprocessor():
    assert 'checkpoint_input_mode = checkpoint.get("model_input_mode", "legacy_npz")' in PREDICTOR_SOURCE
    assert "config.data.input_mode = _runtime_input_mode(checkpoint_input_mode)" in PREDICTOR_SOURCE


def test_case_package_prediction_reports_input_and_radiomics_contracts():
    assert 'results["input_contract"] = {' in PREDICTOR_SOURCE
    assert '"input_mode": "patch_case_package"' in PREDICTOR_SOURCE
    assert '"radiomics_contract": case_manifest["radiomics_contract"]' in PREDICTOR_SOURCE
    assert '"radiomics_audit": model_input["radiomics_audit"]' in PREDICTOR_SOURCE
