"""Schema, normalization, and audits for semantically named radiomics."""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np


RADIOMICS_SCHEMA_NAME = "scanalyze.named_radiomics"
RADIOMICS_SCHEMA_VERSION = "1.0.0"
NORMALIZATION_SCHEMA_NAME = "scanalyze.radiomics_normalization"
NORMALIZATION_SCHEMA_VERSION = "1.0.0"

AVAILABILITY_CODES = {"unavailable": 0, "available": 1}
QUALITY_STATUSES = (
    "passed",
    "mask_unavailable",
    "extraction_failed",
    "invalid_geometry",
    "insufficient_voxels",
    "not_applicable",
)
QUALITY_CODES = {name: index for index, name in enumerate(QUALITY_STATUSES)}


@dataclass(frozen=True)
class RadiomicsRecord:
    series_id: str
    anatomy_id: str
    feature_id: str
    value: Optional[float]
    availability: str
    quality_status: str
    extraction_config_hash: str

    def validate(self) -> None:
        if not self.series_id or not self.anatomy_id or not self.feature_id:
            raise ValueError("series_id, anatomy_id, and feature_id are required")
        if self.availability not in AVAILABILITY_CODES:
            raise ValueError(f"Unknown radiomics availability: {self.availability}")
        if self.quality_status not in QUALITY_CODES:
            raise ValueError(f"Unknown radiomics quality_status: {self.quality_status}")
        if self.availability == "available":
            if self.quality_status != "passed":
                raise ValueError("Available radiomics must have quality_status=passed")
            if self.value is None or not np.isfinite(float(self.value)):
                raise ValueError("Available radiomics requires a finite value")
        elif self.value is not None:
            raise ValueError("Unavailable radiomics cannot carry a measurement value")
        if len(self.extraction_config_hash) != 64:
            raise ValueError("extraction_config_hash must be a sha256 digest")
        try:
            int(self.extraction_config_hash, 16)
        except ValueError as exc:
            raise ValueError("extraction_config_hash must be a sha256 digest") from exc

    def to_dict(self) -> Dict:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict) -> "RadiomicsRecord":
        record = cls(**value)
        record.validate()
        return record


def semantic_key(record: RadiomicsRecord) -> str:
    return f"{record.anatomy_id}|{record.feature_id}"


def stable_bucket_id(value: str, bucket_count: int) -> int:
    if bucket_count < 2:
        raise ValueError("bucket_count must be at least 2")
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return 1 + int.from_bytes(digest[:8], "big") % (bucket_count - 1)


def write_radiomics_records(path: Path, records: Sequence[RadiomicsRecord]) -> None:
    payload = {
        "schema_name": RADIOMICS_SCHEMA_NAME,
        "schema_version": RADIOMICS_SCHEMA_VERSION,
        "records": [record.to_dict() for record in records],
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def radiomics_records_contract(records: Sequence[RadiomicsRecord]) -> Dict:
    semantic_keys = set()
    for record in records:
        record.validate()
        record_key = (record.series_id, record.anatomy_id, record.feature_id)
        if record_key in semantic_keys:
            raise ValueError(f"Duplicate radiomics semantic record: {record_key}")
        semantic_keys.add(record_key)
    return {
        "schema_name": RADIOMICS_SCHEMA_NAME,
        "schema_version": RADIOMICS_SCHEMA_VERSION,
        "extraction_config_hashes": sorted({
            record.extraction_config_hash for record in records
        }),
    }


def read_radiomics_records(path: Path) -> List[RadiomicsRecord]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("schema_name") != RADIOMICS_SCHEMA_NAME:
        raise ValueError("Unsupported radiomics schema")
    if payload.get("schema_version") != RADIOMICS_SCHEMA_VERSION:
        raise ValueError("Unsupported radiomics schema version")
    return [RadiomicsRecord.from_dict(item) for item in payload.get("records", [])]


@dataclass(frozen=True)
class RadiomicsNormalizationArtifact:
    split_name: str
    statistics: Dict[str, Dict[str, float]]
    source_package_ids: Sequence[str] = ()
    extraction_config_hashes: Sequence[str] = ()
    schema_name: str = NORMALIZATION_SCHEMA_NAME
    schema_version: str = NORMALIZATION_SCHEMA_VERSION

    @classmethod
    def fit(
        cls,
        records: Iterable[RadiomicsRecord],
        split_name: str = "train",
        source_package_ids: Sequence[str] = (),
    ) -> "RadiomicsNormalizationArtifact":
        if split_name != "train":
            raise ValueError("Radiomics normalization may only be fit on the train split")
        values: Dict[str, List[float]] = {}
        extraction_config_hashes = set()
        for record in records:
            record.validate()
            extraction_config_hashes.add(record.extraction_config_hash)
            if record.availability == "available":
                values.setdefault(semantic_key(record), []).append(float(record.value))
        if len(extraction_config_hashes) != 1:
            raise ValueError(
                "Radiomics normalization requires exactly one extraction configuration"
            )
        statistics = {}
        for key, measurements in values.items():
            array = np.asarray(measurements, dtype=np.float64)
            statistics[key] = {
                "mean": float(array.mean()),
                "std": float(max(array.std(), 1e-6)),
                "count": int(array.size),
            }
        return cls(
            split_name=split_name,
            statistics=statistics,
            source_package_ids=tuple(sorted(source_package_ids)),
            extraction_config_hashes=tuple(sorted(extraction_config_hashes)),
        )

    def normalize(self, record: RadiomicsRecord) -> float:
        if record.availability != "available":
            return 0.0
        stats = self.statistics.get(semantic_key(record))
        if stats is None:
            return 0.0
        return (float(record.value) - stats["mean"]) / stats["std"]

    def save(self, path: Path) -> None:
        path = Path(path)
        temp_path = path.with_suffix(path.suffix + ".tmp")
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(asdict(self), handle, indent=2)
        temp_path.replace(path)

    @classmethod
    def load(cls, path: Path) -> "RadiomicsNormalizationArtifact":
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        artifact = cls(**payload)
        if artifact.schema_name != NORMALIZATION_SCHEMA_NAME:
            raise ValueError("Unsupported radiomics normalization schema")
        if artifact.schema_version != NORMALIZATION_SCHEMA_VERSION:
            raise ValueError("Unsupported radiomics normalization version")
        if artifact.split_name != "train":
            raise ValueError("Radiomics normalization artifact was not fit on train")
        if artifact.extraction_config_hashes and len(artifact.extraction_config_hashes) != 1:
            raise ValueError("Radiomics normalization mixes extraction configurations")
        return artifact


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalization_artifact_contract(path: Optional[Path]) -> Optional[Dict]:
    if not path:
        return None
    artifact_path = Path(path)
    artifact = RadiomicsNormalizationArtifact.load(artifact_path)
    return {
        "schema_name": artifact.schema_name,
        "schema_version": artifact.schema_version,
        "split_name": artifact.split_name,
        "sha256": _file_sha256(artifact_path),
    }


def build_radiomics_model_contract(
    normalization_path: Optional[Path],
    feature_buckets: int,
    anatomy_buckets: int,
    ablation_mode: str,
) -> Dict:
    return {
        "schema_name": RADIOMICS_SCHEMA_NAME,
        "schema_version": RADIOMICS_SCHEMA_VERSION,
        "normalization_path": str(Path(normalization_path)) if normalization_path else None,
        "normalization": normalization_artifact_contract(normalization_path),
        "feature_buckets": feature_buckets,
        "anatomy_buckets": anatomy_buckets,
        "ablation_mode": ablation_mode,
    }


def validate_radiomics_model_contract(
    saved_contract: Optional[Dict],
    input_mode: str,
    normalization_path: Optional[Path],
    feature_buckets: int,
    anatomy_buckets: int,
    ablation_mode: str,
) -> None:
    if input_mode != "patch_case_package":
        return
    if not saved_contract:
        raise ValueError("Patch checkpoint lacks named radiomics contract")
    expected = build_radiomics_model_contract(
        normalization_path,
        feature_buckets,
        anatomy_buckets,
        ablation_mode,
    )
    saved_comparable = dict(saved_contract)
    expected_comparable = dict(expected)
    saved_comparable.pop("normalization_path", None)
    expected_comparable.pop("normalization_path", None)
    saved_comparable.pop("normalization", None)
    expected_comparable.pop("normalization", None)
    if saved_comparable != expected_comparable:
        raise ValueError(
            "Checkpoint/config named radiomics contract mismatch: "
            f"saved={saved_contract}, expected={expected}"
        )


def resolve_radiomics_normalization_path(
    saved_contract: Optional[Dict],
    configured_path: Optional[Path],
) -> Optional[str]:
    if configured_path:
        return str(configured_path)
    if not saved_contract:
        return None
    saved_path = saved_contract.get("normalization_path")
    if saved_path and Path(saved_path).is_file():
        return str(saved_path)
    return None


def model_arrays_from_records(
    records: Sequence[RadiomicsRecord],
    feature_buckets: int,
    anatomy_buckets: int,
    normalization: Optional[RadiomicsNormalizationArtifact] = None,
) -> Dict[str, np.ndarray]:
    ordered = sorted(
        records,
        key=lambda record: (
            record.series_id,
            record.anatomy_id,
            record.feature_id,
            record.quality_status,
        ),
    )
    return {
        "feature_ids": np.asarray(
            [stable_bucket_id(record.feature_id, feature_buckets) for record in ordered],
            dtype=np.int64,
        ),
        "anatomy_ids": np.asarray(
            [stable_bucket_id(record.anatomy_id, anatomy_buckets) for record in ordered],
            dtype=np.int64,
        ),
        "values": np.asarray(
            [
                normalization.normalize(record)
                if normalization is not None
                else (float(record.value) if record.value is not None else 0.0)
                for record in ordered
            ],
            dtype=np.float32,
        ),
        "availability": np.asarray(
            [AVAILABILITY_CODES[record.availability] for record in ordered],
            dtype=np.int64,
        ),
        "quality": np.asarray(
            [QUALITY_CODES[record.quality_status] for record in ordered],
            dtype=np.int64,
        ),
        "mask": np.ones((len(ordered),), dtype=np.float32),
    }


def radiomics_audit(
    records: Sequence[RadiomicsRecord],
    normalization: Optional[RadiomicsNormalizationArtifact] = None,
    drift_z_threshold: float = 5.0,
) -> Dict:
    quality_counts = {status: 0 for status in QUALITY_STATUSES}
    feature_missingness = {}
    drifted = []
    unseen = []
    for record in records:
        quality_counts[record.quality_status] += 1
        key = semantic_key(record)
        feature_counts = feature_missingness.setdefault(key, {
            "record_count": 0,
            "available_count": 0,
            "unavailable_count": 0,
            "quality_counts": {status: 0 for status in QUALITY_STATUSES},
        })
        feature_counts["record_count"] += 1
        feature_counts[f"{record.availability}_count"] += 1
        feature_counts["quality_counts"][record.quality_status] += 1
        if normalization is not None and record.availability == "available":
            if semantic_key(record) not in normalization.statistics:
                unseen.append({
                    "series_id": record.series_id,
                    "anatomy_id": record.anatomy_id,
                    "feature_id": record.feature_id,
                })
                continue
            normalized = normalization.normalize(record)
            if abs(normalized) > drift_z_threshold:
                drifted.append({
                    "series_id": record.series_id,
                    "anatomy_id": record.anatomy_id,
                    "feature_id": record.feature_id,
                    "normalized_value": normalized,
                })
    available = sum(record.availability == "available" for record in records)
    return {
        "record_count": len(records),
        "available_count": available,
        "unavailable_count": len(records) - available,
        "quality_counts": quality_counts,
        "feature_missingness": feature_missingness,
        "unseen_features": unseen,
        "drifted_features": drifted,
    }


def fit_normalization_from_packages(
    package_dirs: Sequence[Path],
    output_path: Path,
    split_name: str = "train",
) -> RadiomicsNormalizationArtifact:
    if not package_dirs:
        raise ValueError("Cannot fit radiomics normalization without training packages")
    records = []
    for package_dir in package_dirs:
        records.extend(read_radiomics_records(Path(package_dir) / "radiomics.json"))
    artifact = RadiomicsNormalizationArtifact.fit(
        records,
        split_name=split_name,
        source_package_ids=[Path(package_dir).name for package_dir in package_dirs],
    )
    artifact.save(Path(output_path))
    return artifact
