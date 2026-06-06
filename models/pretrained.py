"""Strict pretrained artifact manifests and verified backbone loading."""

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import torch
import torch.nn as nn


PRETRAINED_MANIFEST_SCHEMA = "scanalyze.pretrained_artifact"
PRETRAINED_MANIFEST_VERSION = "1.0.0"
MEDICALNET_RESNET50_ARCHITECTURE = "medicalnet_resnet50_3d"

_STATE_DICT_KEYS = ("state_dict", "model_state_dict", "network_state_dict", "net")
_STRIPPED_KEY_PREFIXES = ("module.", "model.", "backbone.", "encoder.")


@dataclass(frozen=True)
class PretrainedArtifactManifest:
    source: str
    reference: str
    license: str
    architecture: str
    artifact_path: str
    sha256: str
    expected_keys: List[str]
    minimum_required_coverage: float = 0.98
    allowed_unexpected_prefixes: List[str] = field(
        default_factory=lambda: ["fc.", "classifier.", "conv_seg."]
    )
    schema_name: str = PRETRAINED_MANIFEST_SCHEMA
    schema_version: str = PRETRAINED_MANIFEST_VERSION
    manifest_path: Optional[str] = None

    @classmethod
    def load(cls, path: str) -> "PretrainedArtifactManifest":
        manifest_path = Path(path).expanduser().resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Pretrained artifact manifest not found: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data["manifest_path"] = str(manifest_path)
        manifest = cls(**data)
        manifest.validate()
        return manifest

    def validate(self) -> None:
        if self.schema_name != PRETRAINED_MANIFEST_SCHEMA:
            raise ValueError(f"Unsupported pretrained manifest schema: {self.schema_name}")
        if self.schema_version != PRETRAINED_MANIFEST_VERSION:
            raise ValueError(f"Unsupported pretrained manifest version: {self.schema_version}")
        if self.architecture != MEDICALNET_RESNET50_ARCHITECTURE:
            raise ValueError(f"Unsupported pretrained architecture: {self.architecture}")
        if not self.source or not self.reference or not self.license:
            raise ValueError("Pretrained manifest source, reference, and license are required")
        if not self.expected_keys:
            raise ValueError("Pretrained manifest expected_keys cannot be empty")
        if not 0.0 < self.minimum_required_coverage <= 1.0:
            raise ValueError("minimum_required_coverage must be within (0, 1]")
        if len(self.sha256) != 64 or any(ch not in "0123456789abcdef" for ch in self.sha256.lower()):
            raise ValueError("Pretrained artifact sha256 must be a 64-character hex digest")

    def resolved_artifact_path(self) -> Path:
        artifact_path = Path(self.artifact_path).expanduser()
        if not artifact_path.is_absolute():
            if not self.manifest_path:
                raise ValueError("Relative artifact_path requires manifest_path")
            artifact_path = Path(self.manifest_path).parent / artifact_path
        return artifact_path.resolve()

    def to_dict(self) -> Dict:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_key(key: str) -> str:
    normalized = key
    changed = True
    while changed:
        changed = False
        for prefix in _STRIPPED_KEY_PREFIXES:
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):]
                changed = True
    return normalized


def _extract_state_dict(artifact) -> Dict[str, torch.Tensor]:
    state_dict = artifact
    if isinstance(artifact, Mapping):
        for key in _STATE_DICT_KEYS:
            candidate = artifact.get(key)
            if isinstance(candidate, Mapping):
                state_dict = candidate
                break
    if not isinstance(state_dict, Mapping):
        raise ValueError("Pretrained artifact does not contain a state dictionary")

    normalized = {}
    for key, value in state_dict.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            continue
        normalized[_normalize_key(key)] = value.detach().cpu()
    if not normalized:
        raise ValueError("Pretrained artifact state dictionary contains no tensors")
    return normalized


def _is_allowed_unexpected(key: str, allowed_prefixes: List[str]) -> bool:
    return any(key.startswith(prefix) for prefix in allowed_prefixes)


def _required_backbone_parameters(model: nn.Module) -> Dict[str, nn.Parameter]:
    return {
        name: parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("fc.")
    }


def _deterministic_feature_verification(model: nn.Module) -> Dict:
    was_training = model.training
    model.eval()
    values = torch.arange(1 * 1 * 16 * 32 * 32, dtype=torch.float32).reshape(1, 1, 16, 32, 32)
    values = (values / values.numel()) - 0.5
    with torch.no_grad():
        first = model.forward_features(values)
        second = model.forward_features(values)
    if not torch.equal(first, second):
        raise RuntimeError("Deterministic pretrained verification forward pass was not repeatable")
    if not torch.isfinite(first).all():
        raise RuntimeError("Deterministic pretrained verification produced non-finite features")
    digest = hashlib.sha256(first.cpu().numpy().tobytes()).hexdigest()
    model.train(was_training)
    return {
        "input_shape": list(values.shape),
        "output_shape": list(first.shape),
        "feature_sha256": digest,
    }


def load_verified_pretrained(
    model: nn.Module,
    manifest: PretrainedArtifactManifest,
    architecture: str,
) -> Dict:
    """Load a checksummed artifact or raise before training can begin."""
    manifest.validate()
    if architecture != "resnet50":
        raise ValueError(
            f"Verified pretrained mode requires resnet50, received architecture={architecture}"
        )

    artifact_path = manifest.resolved_artifact_path()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Pretrained artifact not found: {artifact_path}")
    actual_sha256 = _sha256_file(artifact_path)
    if actual_sha256.lower() != manifest.sha256.lower():
        raise ValueError(
            f"Pretrained artifact checksum mismatch: expected {manifest.sha256}, got {actual_sha256}"
        )

    artifact = torch.load(artifact_path, map_location="cpu", weights_only=False)
    source_state = _extract_state_dict(artifact)
    expected_keys = {_normalize_key(key) for key in manifest.expected_keys}
    missing_expected_keys = sorted(expected_keys - set(source_state))
    if missing_expected_keys:
        raise ValueError(f"Pretrained artifact is missing expected keys: {missing_expected_keys}")

    model_state = model.state_dict()
    required_parameters = _required_backbone_parameters(model)
    required_numel = sum(parameter.numel() for parameter in required_parameters.values())
    loaded_required_numel = 0
    matched_state = {}
    shape_mismatches = []
    unexpected_keys = []
    allowed_unexpected_keys = []

    for key, value in source_state.items():
        if key not in model_state:
            if _is_allowed_unexpected(key, manifest.allowed_unexpected_prefixes):
                allowed_unexpected_keys.append(key)
            else:
                unexpected_keys.append(key)
            continue
        if tuple(value.shape) != tuple(model_state[key].shape):
            shape_mismatches.append({
                "key": key,
                "artifact_shape": list(value.shape),
                "model_shape": list(model_state[key].shape),
            })
            continue
        matched_state[key] = value
        if key in required_parameters:
            loaded_required_numel += required_parameters[key].numel()

    missing_required_keys = sorted(set(required_parameters) - set(matched_state))
    coverage = loaded_required_numel / max(1, required_numel)
    required_shape_mismatches = [
        item for item in shape_mismatches if item["key"] in required_parameters
    ]
    if unexpected_keys:
        raise ValueError(f"Unexpected pretrained artifact keys: {sorted(unexpected_keys)}")
    if required_shape_mismatches:
        raise ValueError(f"Required pretrained parameter shape mismatches: {required_shape_mismatches}")
    if coverage < manifest.minimum_required_coverage:
        raise ValueError(
            f"Insufficient pretrained backbone coverage: {coverage:.6f} "
            f"< {manifest.minimum_required_coverage:.6f}; missing={missing_required_keys}"
        )

    load_result = model.load_state_dict(matched_state, strict=False)
    verification = _deterministic_feature_verification(model)
    return {
        "initialization_mode": "verified_pretrained",
        "architecture": architecture,
        "artifact_path": str(artifact_path),
        "artifact_sha256": actual_sha256,
        "manifest": manifest.to_dict(),
        "required_parameter_coverage": coverage,
        "loaded_key_count": len(matched_state),
        "missing_required_keys": missing_required_keys,
        "missing_keys": sorted(load_result.missing_keys),
        "unexpected_keys": sorted(load_result.unexpected_keys),
        "allowed_unexpected_artifact_keys": sorted(allowed_unexpected_keys),
        "shape_mismatches": shape_mismatches,
        "verification": verification,
    }


def random_initialization_report(architecture: str) -> Dict:
    return {
        "initialization_mode": "random_init_for_ablation",
        "architecture": architecture,
        "artifact_path": None,
        "artifact_sha256": None,
        "manifest": None,
        "required_parameter_coverage": 0.0,
        "loaded_key_count": 0,
        "missing_required_keys": [],
        "missing_keys": [],
        "unexpected_keys": [],
        "allowed_unexpected_artifact_keys": [],
        "shape_mismatches": [],
        "verification": None,
    }


def resolve_pretrained_manifest(
    initialization_mode: str,
    manifest_path: Optional[str],
) -> Optional[PretrainedArtifactManifest]:
    """Validate explicit initialization intent and load its manifest."""
    if initialization_mode == "verified_pretrained":
        if not manifest_path:
            raise ValueError(
                "verified_pretrained requires model.pretrained_manifest_path"
            )
        return PretrainedArtifactManifest.load(manifest_path)
    if initialization_mode == "random_init_for_ablation":
        if manifest_path:
            raise ValueError(
                "random_init_for_ablation cannot be combined with a pretrained manifest"
            )
        return None
    raise ValueError(
        "initialization_mode must be 'verified_pretrained' or "
        "'random_init_for_ablation'"
    )
