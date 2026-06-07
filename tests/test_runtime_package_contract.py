"""Packaging contract for the shared serving runtime."""

from pathlib import Path
import tomllib


def test_runtime_package_maps_serving_modules_under_one_namespace():
    root = Path(__file__).resolve().parents[1]
    with open(root / "pyproject.toml", "rb") as handle:
        project = tomllib.load(handle)

    assert project["project"]["name"] == "scanalyze-ai-runtime"
    package_dir = project["tool"]["setuptools"]["package-dir"]
    assert package_dir["scanalyze_ai_runtime.inference"] == "inference"
    assert package_dir["scanalyze_ai_runtime.models"] == "models"
    assert package_dir["scanalyze_ai_runtime.preprocessing"] == "preprocessing"
    assert package_dir["scanalyze_ai_runtime.config"] == "config"


def test_runtime_facade_has_no_training_stage_exports():
    source = (
        Path(__file__).resolve().parents[1]
        / "scanalyze_ai_runtime"
        / "__init__.py"
    ).read_text(encoding="utf-8")

    assert "load_model_for_inference" in source
    assert "PatchCasePackageReader" in source
    assert "Trainer" not in source
