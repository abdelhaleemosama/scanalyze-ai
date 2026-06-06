"""Versioned full-coverage case-package storage."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
from typing import Dict, Iterable, List, Optional
from uuid import uuid4

import numpy as np

from .patch_planner import (
    PatchPlanConfig,
    coverage_audit,
    plan_full_coverage_patches,
    read_padded_patch,
)
from .radiomics_schema import (
    RadiomicsNormalizationArtifact,
    RadiomicsRecord,
    model_arrays_from_records,
    radiomics_audit,
    radiomics_records_contract,
    read_radiomics_records,
    write_radiomics_records,
)

try:
    import h5py
except ImportError:
    h5py = None


CASE_PACKAGE_SCHEMA = "scanalyze.full_coverage_case_package"
CASE_PACKAGE_VERSION = "1.1.0"
COMPLETE_MARKER = "PREPROCESSING_COMPLETE"


def is_case_package(path: Path) -> bool:
    path = Path(path)
    return (
        path.is_dir()
        and (path / COMPLETE_MARKER).is_file()
        and (path / "case_manifest.json").is_file()
        and (path / "patch_index.json").is_file()
        and (path / "radiomics.json").is_file()
        and (path / "volumes.h5").is_file()
    )


def _require_h5py() -> None:
    if h5py is None:
        raise ImportError("h5py is required for chunked case-package storage")


def _json_dump(path: Path, value) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=str)


def write_case_package(
    output_dir: Path,
    case_id: str,
    series_records: Iterable[Dict],
    patch_config: PatchPlanConfig,
    case_metadata: Optional[Dict] = None,
) -> Path:
    """Atomically write normalized series and a lazy full-coverage patch index."""
    _require_h5py()
    patch_config.validate()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite case package: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = output_dir.parent / f".{output_dir.name}.incomplete-{uuid4().hex}"
    temp_dir.mkdir(parents=False, exist_ok=False)

    manifest_series: List[Dict] = []
    patch_records: List[Dict] = []
    radiomics_records: List[RadiomicsRecord] = []
    try:
        with h5py.File(temp_dir / "volumes.h5", "w") as store:
            for series_index, record in enumerate(series_records):
                series_id = str(record["series_id"])
                storage_key = f"series_{series_index:04d}"
                lung = np.asarray(record["lung_window"], dtype=np.float32)
                mediastinum = np.asarray(record["mediastinum_window"], dtype=np.float32)
                if lung.shape != mediastinum.shape or lung.ndim != 3:
                    raise ValueError(
                        f"Series {series_id} windows must have matching [D,H,W] shapes"
                    )
                chunk_shape = tuple(
                    min(size, patch)
                    for size, patch in zip(lung.shape, patch_config.patch_shape_dhw)
                )
                group = store.create_group(storage_key)
                group.create_dataset(
                    "lung_window",
                    data=lung,
                    chunks=chunk_shape,
                    compression="gzip",
                    shuffle=True,
                )
                group.create_dataset(
                    "mediastinum_window",
                    data=mediastinum,
                    chunks=chunk_shape,
                    compression="gzip",
                    shuffle=True,
                )
                series_radiomics = list(record.get("radiomics_records", []))
                if not series_radiomics:
                    raise ValueError(
                        f"Series {series_id} must explicitly represent radiomics availability"
                    )
                for radiomics_record in series_radiomics:
                    radiomics_record.validate()
                    if radiomics_record.series_id != series_id:
                        raise ValueError(
                            f"Radiomics series mismatch: {radiomics_record.series_id} != {series_id}"
                        )
                radiomics_records.extend(series_radiomics)

                transform = dict(record.get("transform", {}))
                patches = plan_full_coverage_patches(
                    series_id=series_id,
                    volume_shape_dhw=lung.shape,
                    config=patch_config,
                    normalized_dhw_to_patient_affine=transform.get(
                        "normalized_dhw_to_patient_affine"
                    ),
                    resample_zoom_factors_dhw=transform.get(
                        "resample_zoom_factors_dhw", (1.0, 1.0, 1.0)
                    ),
                    source_slice_references=record.get(
                        "source_slice_references", ()
                    ),
                    priority_mask=record.get("priority_mask"),
                )
                audit = coverage_audit(lung.shape, patches)
                if audit["coverage_fraction"] != 1.0:
                    raise ValueError(
                        f"Patch plan failed complete coverage for {series_id}: {audit}"
                    )
                for patch in patches:
                    patch["series_index"] = series_index
                    patch["storage_key"] = storage_key
                patch_records.extend(patches)
                manifest_series.append({
                    "series_id": series_id,
                    "series_index": series_index,
                    "storage_key": storage_key,
                    "normalized_shape_dhw": list(lung.shape),
                    "target_spacing_dhw": list(record["target_spacing_dhw"]),
                    "transform": transform,
                    "quality": dict(record.get("quality", {})),
                    "source_slice_references": list(
                        record.get("source_slice_references", [])
                    ),
                    "coverage_audit": audit,
                })

        _json_dump(temp_dir / "patch_index.json", {
            "schema_name": patch_config.schema_name,
            "schema_version": patch_config.schema_version,
            "patch_config": patch_config.to_dict(),
            "patches": patch_records,
        })
        radiomics_contract = radiomics_records_contract(radiomics_records)
        if len(radiomics_contract["extraction_config_hashes"]) != 1:
            raise ValueError(
                "Case packages require exactly one radiomics extraction configuration"
            )
        _json_dump(temp_dir / "case_manifest.json", {
            "schema_name": CASE_PACKAGE_SCHEMA,
            "schema_version": CASE_PACKAGE_VERSION,
            "case_id": case_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_mode": "full_coverage_physical_patches",
            "accepted_series_count": len(manifest_series),
            "patch_count": len(patch_records),
            "case_metadata": case_metadata or {},
            "series": manifest_series,
            "radiomics_contract": radiomics_contract,
            "radiomics_audit": radiomics_audit(radiomics_records),
        })
        write_radiomics_records(temp_dir / "radiomics.json", radiomics_records)
        (temp_dir / COMPLETE_MARKER).write_text(
            f"{CASE_PACKAGE_SCHEMA} {CASE_PACKAGE_VERSION}\n",
            encoding="ascii",
        )
        temp_dir.replace(output_dir)
        return output_dir
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise


class PatchCasePackageReader:
    """Lazy reader for one completed case package."""

    def __init__(
        self,
        package_dir: Path,
        normalization_artifact_path: Optional[Path] = None,
        feature_buckets: int = 8192,
        anatomy_buckets: int = 512,
    ):
        _require_h5py()
        self.package_dir = Path(package_dir)
        if not is_case_package(self.package_dir):
            raise ValueError(f"Not a completed case package: {self.package_dir}")
        with open(self.package_dir / "case_manifest.json", encoding="utf-8") as handle:
            self.manifest = json.load(handle)
        with open(self.package_dir / "patch_index.json", encoding="utf-8") as handle:
            self.patch_index = json.load(handle)
        if self.manifest.get("schema_name") != CASE_PACKAGE_SCHEMA:
            raise ValueError("Unsupported case-package schema")
        if self.manifest.get("schema_version") != CASE_PACKAGE_VERSION:
            raise ValueError("Unsupported case-package version")
        if self.patch_index.get("schema_name") != self.patch_index["patch_config"].get(
            "schema_name"
        ):
            raise ValueError("Patch index schema metadata is inconsistent")
        self.patch_shape = tuple(
            self.patch_index["patch_config"]["patch_shape_dhw"]
        )
        self.radiomics_records = read_radiomics_records(
            self.package_dir / "radiomics.json"
        )
        package_radiomics_contract = radiomics_records_contract(self.radiomics_records)
        if self.manifest.get("radiomics_contract") != package_radiomics_contract:
            raise ValueError("Case-package radiomics contract is inconsistent")
        if len(package_radiomics_contract["extraction_config_hashes"]) != 1:
            raise ValueError("Case package mixes radiomics extraction configurations")
        manifest_series_ids = {
            str(series["series_id"]) for series in self.manifest.get("series", [])
        }
        radiomics_series_ids = {
            record.series_id for record in self.radiomics_records
        }
        if radiomics_series_ids != manifest_series_ids:
            raise ValueError(
                "Every package series must have explicit named radiomics availability"
            )
        self.normalization = (
            RadiomicsNormalizationArtifact.load(Path(normalization_artifact_path))
            if normalization_artifact_path
            else None
        )
        if (
            self.normalization is not None
            and self.normalization.extraction_config_hashes
            and list(self.normalization.extraction_config_hashes)
            != package_radiomics_contract["extraction_config_hashes"]
        ):
            raise ValueError(
                "Case package and radiomics normalization use different extraction configurations"
            )
        self.feature_buckets = feature_buckets
        self.anatomy_buckets = anatomy_buckets

    @contextmanager
    def open_store(self):
        with h5py.File(self.package_dir / "volumes.h5", "r") as store:
            yield store

    def read_patch(self, patch_record: Dict, window: str) -> np.ndarray:
        with self.open_store() as store:
            volume = store[patch_record["storage_key"]][window]
            return read_padded_patch(volume, patch_record, self.patch_shape)

    def read_all_model_inputs(self) -> Dict:
        patches = self.patch_index["patches"]
        lung = []
        mediastinum = []
        with self.open_store() as store:
            for patch in patches:
                group = store[patch["storage_key"]]
                lung.append(read_padded_patch(
                    group["lung_window"], patch, self.patch_shape
                ))
                mediastinum.append(read_padded_patch(
                    group["mediastinum_window"], patch, self.patch_shape
                ))
        records_by_series: Dict[str, List[RadiomicsRecord]] = {}
        for record in self.radiomics_records:
            records_by_series.setdefault(record.series_id, []).append(record)
        arrays_by_series = {
            series_id: model_arrays_from_records(
                records,
                feature_buckets=self.feature_buckets,
                anatomy_buckets=self.anatomy_buckets,
                normalization=self.normalization,
            )
            for series_id, records in records_by_series.items()
        }
        max_tokens = max(
            (arrays["mask"].shape[0] for arrays in arrays_by_series.values()),
            default=1,
        )
        token_fields = {
            "radiomics_feature_ids": (np.int64, 0),
            "radiomics_anatomy_ids": (np.int64, 0),
            "radiomics_values": (np.float32, 0.0),
            "radiomics_availability": (np.int64, 0),
            "radiomics_quality": (np.int64, 0),
            "radiomics_mask": (np.float32, 0.0),
        }
        radiomics_tensors = {
            key: np.full((len(patches), max_tokens), fill, dtype=dtype)
            for key, (dtype, fill) in token_fields.items()
        }
        source_names = {
            "radiomics_feature_ids": "feature_ids",
            "radiomics_anatomy_ids": "anatomy_ids",
            "radiomics_values": "values",
            "radiomics_availability": "availability",
            "radiomics_quality": "quality",
            "radiomics_mask": "mask",
        }
        for patch_index, patch in enumerate(patches):
            arrays = arrays_by_series.get(patch["series_id"])
            if arrays is None:
                continue
            token_count = arrays["mask"].shape[0]
            for destination, source in source_names.items():
                radiomics_tensors[destination][patch_index, :token_count] = arrays[source]
        return {
            "lung_window": np.stack(lung).astype(np.float32),
            "mediastinum_window": np.stack(mediastinum).astype(np.float32),
            **radiomics_tensors,
            "patch_mask": np.ones((len(patches),), dtype=np.float32),
            "patch_series_index": np.asarray(
                [patch["series_index"] for patch in patches], dtype=np.int64
            ),
            "series_mask": np.ones(
                (self.manifest["accepted_series_count"],), dtype=np.float32
            ),
            "patch_references": patches,
            "case_manifest": self.manifest,
            "radiomics_records": [record.to_dict() for record in self.radiomics_records],
            "radiomics_audit": radiomics_audit(
                self.radiomics_records, self.normalization
            ),
        }

    def map_attribution_to_source_slices(self, patch_ids: Iterable[str]) -> List[Dict]:
        """Record attribution presence for every raw source slice."""
        selected = set(patch_ids)
        attributed_keys = set()
        for patch in self.patch_index["patches"]:
            if patch["patch_id"] not in selected:
                continue
            for reference in patch.get("source_slice_references", []):
                attributed_keys.add(
                    reference.get("sop_instance_uid") or reference.get("path")
                )
        records = []
        for series in self.manifest["series"]:
            for reference in series.get("source_slice_references", []):
                key = reference.get("sop_instance_uid") or reference.get("path")
                records.append({
                    **reference,
                    "series_id": series["series_id"],
                    "has_attribution": key in attributed_keys,
                })
        return records
