"""Deterministic complete-volume physical patch planning."""

from dataclasses import asdict, dataclass
import hashlib
from itertools import product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


PATCH_SCHEMA_NAME = "scanalyze.physical_patch_index"
PATCH_SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class PatchPlanConfig:
    patch_shape_dhw: Tuple[int, int, int] = (96, 160, 160)
    overlap_dhw: Tuple[int, int, int] = (32, 48, 48)
    edge_padding_mode: str = "constant"
    edge_padding_value: float = 0.0
    schema_name: str = PATCH_SCHEMA_NAME
    schema_version: str = PATCH_SCHEMA_VERSION

    def validate(self) -> None:
        if len(self.patch_shape_dhw) != 3 or len(self.overlap_dhw) != 3:
            raise ValueError("patch shape and overlap must contain D, H, W")
        if any(value <= 0 for value in self.patch_shape_dhw):
            raise ValueError("patch dimensions must be positive")
        if any(value < 0 for value in self.overlap_dhw):
            raise ValueError("patch overlap cannot be negative")
        if any(o >= p for o, p in zip(self.overlap_dhw, self.patch_shape_dhw)):
            raise ValueError("patch overlap must be smaller than patch shape")
        if self.edge_padding_mode != "constant":
            raise ValueError("Only deterministic constant edge padding is supported")

    def to_dict(self) -> Dict:
        return asdict(self)


def _axis_starts(size: int, patch: int, overlap: int) -> List[int]:
    if size <= patch:
        return [0]
    stride = patch - overlap
    starts = list(range(0, size - patch + 1, stride))
    final_start = size - patch
    if starts[-1] != final_start:
        starts.append(final_start)
    return starts


def _physical_bounds(
    start_dhw: Sequence[int],
    valid_end_dhw: Sequence[int],
    normalized_dhw_to_patient_affine: Optional[Sequence[Sequence[float]]],
) -> Optional[Dict[str, List[float]]]:
    if normalized_dhw_to_patient_affine is None:
        return None
    affine = np.asarray(normalized_dhw_to_patient_affine, dtype=np.float64)
    if affine.shape != (4, 4):
        raise ValueError("normalized_dhw_to_patient_affine must be 4x4")
    corners = []
    end_inclusive = [max(start, end - 1) for start, end in zip(start_dhw, valid_end_dhw)]
    for corner in product(*zip(start_dhw, end_inclusive)):
        patient = affine @ np.asarray([*corner, 1.0], dtype=np.float64)
        corners.append(patient[:3])
    corners_array = np.asarray(corners)
    return {
        "min_xyz_mm": corners_array.min(axis=0).tolist(),
        "max_xyz_mm": corners_array.max(axis=0).tolist(),
    }


def _source_slice_references(
    start_d: int,
    valid_end_d: int,
    resample_zoom_d: float,
    source_references: Sequence[Dict],
) -> List[Dict]:
    if not source_references:
        return []
    source_start = max(0, int(np.floor(start_d / max(resample_zoom_d, 1e-8))))
    source_end = min(
        len(source_references),
        int(np.ceil(valid_end_d / max(resample_zoom_d, 1e-8))) + 1,
    )
    return [dict(item) for item in source_references[source_start:source_end]]


def plan_full_coverage_patches(
    series_id: str,
    volume_shape_dhw: Sequence[int],
    config: PatchPlanConfig,
    normalized_dhw_to_patient_affine: Optional[Sequence[Sequence[float]]] = None,
    resample_zoom_factors_dhw: Sequence[float] = (1.0, 1.0, 1.0),
    source_slice_references: Sequence[Dict] = (),
    priority_mask: Optional[np.ndarray] = None,
) -> List[Dict]:
    """Plan deterministic overlapping patches whose union covers the volume."""
    config.validate()
    shape = tuple(int(value) for value in volume_shape_dhw)
    starts_by_axis = [
        _axis_starts(size, patch, overlap)
        for size, patch, overlap in zip(
            shape, config.patch_shape_dhw, config.overlap_dhw
        )
    ]
    records = []
    for start in product(*starts_by_axis):
        requested_end = tuple(s + p for s, p in zip(start, config.patch_shape_dhw))
        valid_end = tuple(min(e, size) for e, size in zip(requested_end, shape))
        pad_after = tuple(max(0, e - size) for e, size in zip(requested_end, shape))
        priority = 0.0
        if priority_mask is not None:
            slices = tuple(slice(s, e) for s, e in zip(start, valid_end))
            priority = float(np.asarray(priority_mask[slices]).mean())
        stable_key = (
            f"{series_id}:{','.join(map(str, start))}:"
            f"{','.join(map(str, config.patch_shape_dhw))}:{config.schema_version}"
        )
        records.append({
            "patch_id": hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:24],
            "series_id": series_id,
            "start_dhw": list(start),
            "requested_end_dhw": list(requested_end),
            "valid_end_dhw": list(valid_end),
            "pad_after_dhw": list(pad_after),
            "physical_bounds": _physical_bounds(
                start, valid_end, normalized_dhw_to_patient_affine
            ),
            "source_slice_references": _source_slice_references(
                start[0],
                valid_end[0],
                float(resample_zoom_factors_dhw[0]),
                source_slice_references,
            ),
            "anatomy_priority": priority,
            "quality_status": "valid",
        })
    records.sort(
        key=lambda item: (
            -item["anatomy_priority"],
            item["start_dhw"][0],
            item["start_dhw"][1],
            item["start_dhw"][2],
        )
    )
    return records


def coverage_audit(volume_shape_dhw: Sequence[int], patches: Iterable[Dict]) -> Dict:
    """Return the exact valid-voxel coverage of a patch plan."""
    shape = tuple(int(value) for value in volume_shape_dhw)
    covered = np.zeros(shape, dtype=np.bool_)
    patch_count = 0
    for patch in patches:
        start = patch["start_dhw"]
        end = patch["valid_end_dhw"]
        covered[tuple(slice(s, e) for s, e in zip(start, end))] = True
        patch_count += 1
    covered_voxels = int(covered.sum())
    total_voxels = int(covered.size)
    return {
        "patch_count": patch_count,
        "covered_voxels": covered_voxels,
        "total_valid_voxels": total_voxels,
        "coverage_fraction": covered_voxels / max(1, total_voxels),
        "uncovered_voxels": total_voxels - covered_voxels,
    }


def read_padded_patch(
    volume,
    patch_record: Dict,
    patch_shape_dhw: Sequence[int],
    padding_value: float = 0.0,
) -> np.ndarray:
    """Read one patch lazily from an array-like volume and pad only at edges."""
    start = patch_record["start_dhw"]
    end = patch_record["valid_end_dhw"]
    patch = np.asarray(
        volume[tuple(slice(s, e) for s, e in zip(start, end))],
        dtype=np.float32,
    )
    output = np.full(tuple(patch_shape_dhw), padding_value, dtype=np.float32)
    output[tuple(slice(0, size) for size in patch.shape)] = patch
    return output
