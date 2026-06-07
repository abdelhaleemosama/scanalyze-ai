"""Source contracts for strict release-checkpoint loading."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PREDICTOR_SOURCE = (ROOT / "inference" / "predictor.py").read_text(encoding="utf-8")
TIER2_SOURCE = (ROOT / "training" / "tier2_trainer.py").read_text(encoding="utf-8")
RUNTIME_SOURCE = (ROOT / "scanalyze_ai_runtime" / "__init__.py").read_text(
    encoding="utf-8"
)


def test_strict_serving_requires_complete_checkpoint_and_exact_config():
    assert "STRICT_SERVING_CHECKPOINT_FIELDS" in PREDICTOR_SOURCE
    assert "_validate_strict_serving_checkpoint(checkpoint, config)" in PREDICTOR_SOURCE
    assert "Strict serving checkpoint/runtime config mismatch" in PREDICTOR_SOURCE
    assert "Strict serving rejects feature-extractor architecture mismatch" in PREDICTOR_SOURCE
    assert "Strict serving requires a bundled tokenizer artifact" in PREDICTOR_SOURCE
    assert "local_files_only=True" in PREDICTOR_SOURCE


def test_tier2_checkpoint_persists_effective_config():
    assert "'config': self.config.to_dict()" in TIER2_SOURCE


def test_strict_serving_runtime_contract_is_versioned():
    assert 'RUNTIME_CONTRACT_VERSION = "2.1.0"' in RUNTIME_SOURCE
