"""Patient-level DICOM series discovery, filtering, and loading."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False


logger = logging.getLogger(__name__)

FILENAME_RE = re.compile(r"IMG(?P<series>\d+)[-_](?P<instance>\d+)", re.IGNORECASE)
REJECT_TOKENS = (
    "LOCALIZER",
    "SCOUT",
    "TOPO",
    "TOPOGRAM",
    "SURVIEW",
    "DOSE",
    "SCREENSHOT",
    "SECONDARY",
    "CAPTURE",
)


def _parse_filename(path: Path) -> Tuple[Optional[int], Optional[int]]:
    match = FILENAME_RE.search(path.name)
    if not match:
        return None, None
    return int(match.group("series")), int(match.group("instance"))


def _float_list(value, limit: Optional[int] = None) -> Optional[List[float]]:
    try:
        values = [float(item) for item in value]
    except Exception:
        return None
    return values[:limit] if limit is not None else values


def _read_metadata(path: Path):
    try:
        return pydicom.dcmread(str(path), stop_before_pixels=True)
    except Exception:
        try:
            return pydicom.dcmread(str(path), stop_before_pixels=True, force=True)
        except Exception:
            return None


def _metadata(path: Path, ds) -> Dict:
    filename_series, filename_instance = _parse_filename(path)
    instance_number = getattr(ds, "InstanceNumber", None)
    try:
        instance_number = int(instance_number) if instance_number is not None else None
    except Exception:
        instance_number = None

    return {
        "path": str(path),
        "filename_series_number": filename_series,
        "filename_instance_number": filename_instance,
        "study_instance_uid": str(getattr(ds, "StudyInstanceUID", "")) or None,
        "series_instance_uid": str(getattr(ds, "SeriesInstanceUID", "")) or None,
        "series_number": str(getattr(ds, "SeriesNumber", "")) or None,
        "instance_number": instance_number,
        "modality": str(getattr(ds, "Modality", "")) or None,
        "image_type": [str(item) for item in getattr(ds, "ImageType", [])],
        "series_description": str(getattr(ds, "SeriesDescription", "")) or "",
        "body_part_examined": str(getattr(ds, "BodyPartExamined", "")) or "",
        "convolution_kernel": str(getattr(ds, "ConvolutionKernel", "")) or "",
        "rows": int(getattr(ds, "Rows", 0) or 0),
        "columns": int(getattr(ds, "Columns", 0) or 0),
        "pixel_spacing": _float_list(getattr(ds, "PixelSpacing", []), 2),
        "image_position_patient": _float_list(getattr(ds, "ImagePositionPatient", []), 3),
        "image_orientation_patient": _float_list(getattr(ds, "ImageOrientationPatient", []), 6),
        "frame_of_reference_uid": str(getattr(ds, "FrameOfReferenceUID", "")) or None,
        "sop_instance_uid": str(getattr(ds, "SOPInstanceUID", "")) or None,
        "slice_thickness": float(getattr(ds, "SliceThickness", 1) or 1),
    }


def _sort_key(entry: Dict) -> Tuple[int, float, str]:
    md = entry["metadata"]
    ipp = md.get("image_position_patient")
    iop = md.get("image_orientation_patient")
    if ipp is not None and iop is not None:
        try:
            row = np.asarray(iop[:3], dtype=np.float64)
            col = np.asarray(iop[3:6], dtype=np.float64)
            normal = np.cross(row, col)
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal = normal / norm
                position = np.asarray(ipp[:3], dtype=np.float64)
                return (0, float(np.dot(position, normal)), entry["path"].name)
        except Exception:
            pass
    if ipp is not None and len(ipp) >= 3:
        return (1, float(ipp[2]), entry["path"].name)
    if md.get("instance_number") is not None:
        return (2, float(md["instance_number"]), entry["path"].name)
    if md.get("filename_instance_number") is not None:
        return (3, float(md["filename_instance_number"]), entry["path"].name)
    return (4, 0.0, entry["path"].name)


def _ordering_name(entries: List[Dict]) -> str:
    if not entries:
        return "none"
    return {
        0: "image_position_projected_on_orientation_normal",
        1: "image_position_z",
        2: "instance_number",
        3: "filename_instance_number",
        4: "filename",
    }.get(_sort_key(entries[0])[0], "filename")


def _reject_text(*values) -> bool:
    text = " ".join(str(value or "").upper().replace("_", " ") for value in values)
    return any(token in text for token in REJECT_TOKENS)


def discover_candidate_series(dicom_dir: Path) -> List[Dict]:
    if not HAS_PYDICOM:
        return []
    groups: Dict[str, List[Dict]] = {}
    unreadable = 0
    for path in sorted(p for p in dicom_dir.rglob("*") if p.is_file()):
        ds = _read_metadata(path)
        if ds is None:
            unreadable += 1
            continue
        md = _metadata(path, ds)
        if md["series_instance_uid"]:
            key = (
                f"study:{md['study_instance_uid'] or 'unknown'}:"
                f"series:{md['series_instance_uid']}"
            )
        elif md["filename_series_number"] is not None:
            key = (
                f"study:{md['study_instance_uid'] or 'unknown'}:"
                f"filename-series:{md['filename_series_number']}"
            )
        else:
            key = f"study:{md['study_instance_uid'] or 'unknown'}:unknown-series"
        groups.setdefault(key, []).append({"path": path, "metadata": md})

    candidates = []
    for key, entries in groups.items():
        entries.sort(key=_sort_key)
        first = entries[0]["metadata"]
        candidates.append({
            "series_key": key,
            "entries": entries,
            "slice_count": len(entries),
            "modality": first.get("modality"),
            "image_type": first.get("image_type") or [],
            "series_description": first.get("series_description") or "",
            "body_part_examined": first.get("body_part_examined") or "",
            "convolution_kernel": first.get("convolution_kernel") or "",
            "series_instance_uid": first.get("series_instance_uid"),
            "study_instance_uid": first.get("study_instance_uid"),
            "filename_series_number": first.get("filename_series_number"),
            "rows": first.get("rows"),
            "columns": first.get("columns"),
            "pixel_spacing": first.get("pixel_spacing"),
            "orientation": first.get("image_orientation_patient"),
            "frame_of_reference_uid": first.get("frame_of_reference_uid"),
            "unreadable_file_count": unreadable,
            "warnings": [],
            "accepted": True,
            "rejection_reason": None,
        })
    return candidates


def _validate(candidate: Dict) -> Dict:
    candidate = dict(candidate)
    candidate["warnings"] = list(candidate.get("warnings", []))
    modality = str(candidate.get("modality") or "").upper()
    image_type = " ".join(str(item).upper() for item in candidate.get("image_type", []))
    description = str(candidate.get("series_description") or "").upper()
    body_part = str(candidate.get("body_part_examined") or "").upper()

    if modality and modality != "CT":
        candidate["accepted"] = False
        candidate["rejection_reason"] = f"non_ct_modality:{modality}"
    elif _reject_text(image_type, description, body_part):
        candidate["accepted"] = False
        candidate["rejection_reason"] = "non_diagnostic_series"
    elif candidate["slice_count"] < 4:
        candidate["accepted"] = False
        candidate["rejection_reason"] = "too_few_slices"
    elif not candidate.get("pixel_spacing") or not candidate.get("orientation"):
        candidate["accepted"] = False
        candidate["rejection_reason"] = "missing_physical_geometry"
    elif not any(
        entry["metadata"].get("image_position_patient")
        for entry in candidate["entries"]
    ):
        candidate["accepted"] = False
        candidate["rejection_reason"] = "missing_slice_positions"

    rows = {entry["metadata"].get("rows") for entry in candidate["entries"]}
    columns = {entry["metadata"].get("columns") for entry in candidate["entries"]}
    if len(rows) > 1 or len(columns) > 1:
        candidate["warnings"].append("Inconsistent rows/columns; majority shape will be used")

    spacings = {
        tuple(entry["metadata"].get("pixel_spacing") or [])
        for entry in candidate["entries"]
        if entry["metadata"].get("pixel_spacing")
    }
    if len(spacings) > 1:
        candidate["warnings"].append("Inconsistent pixel spacing across slices")

    orientations = {
        tuple(round(value, 4) for value in (entry["metadata"].get("image_orientation_patient") or []))
        for entry in candidate["entries"]
        if entry["metadata"].get("image_orientation_patient")
    }
    if len(orientations) > 1:
        candidate["warnings"].append("Inconsistent image orientation across slices")

    positions = []
    for entry in candidate["entries"]:
        key = _sort_key(entry)
        if key[0] <= 1:
            positions.append(round(key[1], 3))
    if positions:
        if len(set(positions)) != len(positions):
            candidate["warnings"].append("Duplicate slice positions detected")
        diffs = np.diff(sorted(positions))
        if len(diffs) > 1 and float(np.median(np.abs(diffs - np.median(diffs)))) > 0.25:
            candidate["warnings"].append("Irregular slice spacing detected")
    else:
        candidate["warnings"].append("Missing physical slice positions; fallback ordering will be used")
    return candidate


def _rank(candidate: Dict) -> Tuple:
    image_type = {str(item).upper() for item in candidate.get("image_type", [])}
    original_primary = int("ORIGINAL" in image_type and "PRIMARY" in image_type)
    has_geometry = int(bool(candidate.get("orientation") and candidate.get("pixel_spacing")))
    accepted = int(candidate.get("accepted", False))
    filename_series = candidate.get("filename_series_number")
    filename_order = -int(filename_series) if filename_series is not None else 0
    return (
        accepted,
        original_primary,
        has_geometry,
        min(int(candidate.get("slice_count", 0)), 800),
        -len(candidate.get("warnings", [])),
        filename_order,
    )


def _series_text_signature(candidate: Dict) -> Tuple[str, str, Tuple[str, ...]]:
    image_type = tuple(sorted(str(item).upper() for item in candidate.get("image_type", [])))
    return (
        str(candidate.get("series_description") or "").upper(),
        str(candidate.get("convolution_kernel") or "").upper(),
        image_type,
    )


def _signature(candidate: Dict) -> Tuple:
    positions = []
    for entry in candidate["entries"]:
        key = _sort_key(entry)
        if key[0] <= 1:
            positions.append(round(key[1], 1))
    position_sig = (min(positions), max(positions), len(set(positions))) if positions else None
    return (
        candidate.get("slice_count"),
        candidate.get("rows"),
        candidate.get("columns"),
        tuple(round(v, 3) for v in (candidate.get("pixel_spacing") or [])),
        tuple(round(v, 3) for v in (candidate.get("orientation") or [])),
        position_sig,
        _series_text_signature(candidate),
    )


def _dedupe(candidates: List[Dict]) -> List[Dict]:
    best: Dict[Tuple, Dict] = {}
    for candidate in candidates:
        sig = _signature(candidate)
        current = best.get(sig)
        if current is None or _rank(candidate) > _rank(current):
            if current is not None:
                current["accepted"] = False
                current["rejection_reason"] = "duplicate_equivalent_reconstruction"
            best[sig] = candidate
        else:
            candidate["accepted"] = False
            candidate["rejection_reason"] = "duplicate_equivalent_reconstruction"
    return list(best.values())


def _series_role(candidate: Dict) -> str:
    text = " ".join([
        str(candidate.get("series_description") or ""),
        str(candidate.get("convolution_kernel") or ""),
    ]).upper()
    if any(token in text for token in ("LUNG", "SHARP", "BONE")):
        return "diagnostic_lung_reconstruction"
    if any(token in text for token in ("SOFT", "MEDIAST", "STANDARD")):
        return "diagnostic_soft_tissue_reconstruction"
    return "diagnostic_ct_reconstruction"


def _spacing(entries: List[Dict], first_slice) -> Tuple[float, float, float]:
    md = entries[0]["metadata"]
    pixel_spacing = md.get("pixel_spacing") or [1.0, 1.0]
    positions = [float(_sort_key(entry)[1]) for entry in entries if _sort_key(entry)[0] <= 1]
    if len(positions) > 1:
        diffs = np.abs(np.diff(sorted(positions)))
        diffs = diffs[diffs > 1e-6]
        slice_spacing = float(np.median(diffs)) if len(diffs) else float(getattr(first_slice, "SliceThickness", 1.0) or 1.0)
    else:
        slice_spacing = float(getattr(first_slice, "SliceThickness", 1.0) or 1.0)
    return (float(pixel_spacing[0]), float(pixel_spacing[1]), slice_spacing)


def _load_candidate(candidate: Dict) -> Tuple[np.ndarray, Dict]:
    entries = sorted(candidate["entries"], key=_sort_key)
    loaded = []
    for entry in entries:
        try:
            ds = pydicom.dcmread(str(entry["path"]), force=True)
            _ = ds.pixel_array
            loaded.append((entry, ds))
        except Exception as exc:
            candidate["warnings"].append(f"Unreadable pixel data skipped: {entry['path'].name}: {exc}")
    if not loaded:
        raise ValueError("No readable pixel data in selected series")

    shape_counts: Dict[Tuple[int, int], int] = {}
    for _, ds in loaded:
        shape = tuple(ds.pixel_array.shape)
        shape_counts[shape] = shape_counts.get(shape, 0) + 1
    majority_shape = max(shape_counts, key=shape_counts.get)
    if len(shape_counts) > 1:
        candidate["warnings"].append(f"Inconsistent pixel shapes; kept majority shape {majority_shape}")
        loaded = [(entry, ds) for entry, ds in loaded if tuple(ds.pixel_array.shape) == majority_shape]

    images = []
    for _, ds in loaded:
        image = ds.pixel_array.astype(np.float32)
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        images.append(image * slope + intercept)
    volume = np.stack(images).astype(np.float32)

    first_entry, first_slice = loaded[0]
    first_md = first_entry["metadata"]
    metadata = {
        "spacing": _spacing([entry for entry, _ in loaded], first_slice),
        "num_slices": int(volume.shape[0]),
        "modality": str(getattr(first_slice, "Modality", first_md.get("modality") or "CT")),
        "series_id": candidate.get("series_instance_uid") or candidate["series_key"],
        "series_key": candidate["series_key"],
        "series_instance_uid": candidate.get("series_instance_uid"),
        "study_instance_uid": candidate.get("study_instance_uid"),
        "filename_series_number": candidate.get("filename_series_number"),
        "series_description": candidate.get("series_description", ""),
        "convolution_kernel": candidate.get("convolution_kernel", ""),
        "image_type": candidate.get("image_type", []),
        "rows": int(volume.shape[1]),
        "columns": int(volume.shape[2]),
        "coordinate_ordering": _ordering_name([entry for entry, _ in loaded]),
        "series_role": _series_role(candidate),
        "selection_warnings": list(candidate.get("warnings", [])),
        "rejection_reason": candidate.get("rejection_reason"),
        "source_slice_references": [
            {
                "path": str(entry["path"]),
                "sop_instance_uid": entry["metadata"].get("sop_instance_uid"),
                "series_instance_uid": entry["metadata"].get("series_instance_uid"),
                "study_instance_uid": entry["metadata"].get("study_instance_uid"),
                "frame_of_reference_uid": entry["metadata"].get("frame_of_reference_uid"),
                "image_position_patient": entry["metadata"].get("image_position_patient"),
                "image_orientation_patient": entry["metadata"].get("image_orientation_patient"),
                "pixel_spacing": entry["metadata"].get("pixel_spacing"),
                "slice_thickness": entry["metadata"].get("slice_thickness"),
                "rows": entry["metadata"].get("rows"),
                "columns": entry["metadata"].get("columns"),
                "instance_number": entry["metadata"].get("instance_number"),
            }
            for entry, _ in loaded
        ],
    }
    if first_md.get("image_position_patient"):
        metadata["image_position_patient"] = first_md["image_position_patient"]
        metadata["slice_positions_patient"] = [
            entry["metadata"]["image_position_patient"]
            for entry, _ in loaded
            if entry["metadata"].get("image_position_patient")
        ]
    if first_md.get("image_orientation_patient"):
        metadata["image_orientation_patient"] = first_md["image_orientation_patient"]
    if first_md.get("frame_of_reference_uid"):
        metadata["frame_of_reference_uid"] = first_md["frame_of_reference_uid"]
    return volume, metadata


def load_valid_series(
    dicom_dir: Path,
    max_series_count: Optional[int] = None,
    allow_fallback: bool = True,
) -> List[Dict]:
    """Load accepted CT series, falling back to the best available series."""
    candidates = [_validate(candidate) for candidate in discover_candidate_series(dicom_dir)]
    if not candidates:
        raise ValueError(f"No readable DICOM metadata found in {dicom_dir}")

    accepted = _dedupe([candidate for candidate in candidates if candidate["accepted"]])
    accepted.sort(key=_rank, reverse=True)
    selected = accepted
    if max_series_count is not None:
        selected = accepted[:max(1, int(max_series_count))]
    fallback_used = False

    if not selected:
        if not allow_fallback:
            rejection_summary = {
                candidate["series_key"]: candidate.get("rejection_reason")
                for candidate in candidates
            }
            raise ValueError(
                f"No diagnostic CT series passed physical validation: {rejection_summary}"
            )
        fallback_used = True
        candidates.sort(key=_rank, reverse=True)
        selected = candidates[:1]
        selected[0]["warnings"].append(
            "No clean diagnostic CT series accepted; used best available fallback series"
        )

    loaded = []
    for index, candidate in enumerate(selected):
        try:
            volume, metadata = _load_candidate(candidate)
        except Exception as exc:
            logger.warning("Failed to load selected series %s: %s", candidate["series_key"], exc)
            continue
        metadata["series_index"] = index
        metadata["fallback_used"] = fallback_used
        metadata["all_discovered_series_count"] = len(candidates)
        metadata["accepted_series_count"] = len(accepted)
        metadata["series_routing_audit"] = [
            {
                "series_key": item["series_key"],
                "series_instance_uid": item.get("series_instance_uid"),
                "accepted": bool(item.get("accepted")),
                "rejection_reason": item.get("rejection_reason"),
                "warnings": list(item.get("warnings", [])),
                "slice_count": int(item.get("slice_count", 0)),
            }
            for item in candidates
        ]
        loaded.append({"volume": volume, "metadata": metadata})
    if not loaded:
        raise ValueError("No selected DICOM series had readable pixel data")
    return loaded
