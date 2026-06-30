"""Finding-specific patch Grad-CAM++ and raw-slice visualization artifacts."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import logging
from pathlib import Path
import shutil
from threading import RLock
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage
import torch
import torch.nn.functional as F


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Compatibility wrappers used by AI Inference visualization_service
# ---------------------------------------------------------------------------

class GradCAMPlusPlus3D:
    """Single-volume Grad-CAM++ used by AI Inference's VisualizationService.

    Wraps the feature extractor and produces a combined heatmap from the
    lung and mediastinum windows for a single finding.
    """

    def __init__(self, feature_extractor):
        self.feature_extractor = feature_extractor

    def generate(
        self,
        lung_window: "torch.Tensor",
        mediastinum_window: "torch.Tensor",
        radiomics: "torch.Tensor",
        finding_classifier,
        target_class_idx: int = 0,
        normalize: bool = True,
    ) -> Dict:
        device = next(self.feature_extractor.parameters()).device
        self.feature_extractor.eval()
        finding_classifier.eval()

        heatmaps = []
        for window_tensor in (lung_window, mediastinum_window):
            volume = window_tensor.to(device)
            if volume.dim() == 3:
                volume = volume.unsqueeze(0).unsqueeze(0)
            elif volume.dim() == 4:
                volume = volume.unsqueeze(0)
            volume.requires_grad_(True)

            activations = {}
            gradients = {}

            target_layer = self._resolve_target_layer()

            def _fwd(module, inp, out):
                activations["value"] = out.detach()

            def _bwd(module, grad_in, grad_out):
                gradients["value"] = grad_out[0].detach()

            fwd_handle = target_layer.register_forward_hook(_fwd)
            bwd_handle = target_layer.register_full_backward_hook(_bwd)

            try:
                features = self.feature_extractor(volume, radiomics.to(device))
                if isinstance(features, dict):
                    features = features.get("fused", features.get("features"))
                logits = finding_classifier(features)

                self.feature_extractor.zero_grad()
                finding_classifier.zero_grad()

                target = logits[0, target_class_idx]
                target.backward(retain_graph=True)

                act = activations["value"]
                grad = gradients["value"]

                grad_2 = grad.pow(2)
                grad_3 = grad.pow(3)
                act_sum = act.sum(dim=(2, 3, 4), keepdim=True)
                alpha = grad_2 / (2 * grad_2 + act_sum * grad_3 + 1e-8)
                weights = (alpha * F.relu(grad)).sum(dim=(2, 3, 4), keepdim=True)
                cam = F.relu((weights * act).sum(dim=1, keepdim=True))
                cam = F.interpolate(
                    cam,
                    size=volume.shape[2:],
                    mode="trilinear",
                    align_corners=False,
                ).squeeze(0).squeeze(0)
                heatmaps.append(cam.detach().cpu().numpy())
            finally:
                fwd_handle.remove()
                bwd_handle.remove()

        combined = np.maximum(heatmaps[0], heatmaps[1])
        if normalize and combined.max() > 0:
            combined = combined / combined.max()

        return {
            "combined_heatmap": combined,
            "lung_heatmap": heatmaps[0],
            "mediastinum_heatmap": heatmaps[1],
        }

    def _resolve_target_layer(self):
        if hasattr(self.feature_extractor, "cnn"):
            cnn = self.feature_extractor.cnn
            if hasattr(cnn, "layer4"):
                return cnn.layer4
            children = list(cnn.children())
            if children:
                return children[-1]
        children = list(self.feature_extractor.children())
        return children[-1] if children else self.feature_extractor


class HeatmapVisualizer:
    """Sentinel / thin wrapper so AI Inference can detect that the
    training runtime provides visualization utilities."""

    def overlay_on_slice(
        self,
        ct_slice: np.ndarray,
        heatmap_slice: np.ndarray,
        threshold: float = 0.3,
    ) -> np.ndarray:
        mask = heatmap_slice >= threshold
        overlay = np.stack([ct_slice] * 3, axis=-1) if ct_slice.ndim == 2 else ct_slice.copy()
        overlay = overlay.astype(np.float64)
        if mask.any():
            intensity = heatmap_slice[mask]
            overlay[mask, 0] = np.clip(overlay[mask, 0] + intensity * 128, 0, 255)
        return overlay.astype(np.uint8)

VISUALIZATION_SCHEMA_NAME = "scanalyze.finding_visualization"
VISUALIZATION_SCHEMA_VERSION = "1.0.0"
THRESHOLD_POLICY_VERSION = "hysteresis-v1"
PHYSICAL_INTERSECTION_EPSILON_MM = 1e-3


@dataclass(frozen=True)
class AttributionThresholdPolicy:
    """Versioned fixed thresholds for complete connected attribution regions."""

    seed_threshold: float = 0.7
    continuation_threshold: float = 0.35
    min_region_voxels: int = 8
    version: str = THRESHOLD_POLICY_VERSION

    def validate(self) -> None:
        if not 0.0 <= self.continuation_threshold <= self.seed_threshold <= 1.0:
            raise ValueError("Attribution thresholds must satisfy 0 <= continuation <= seed <= 1")
        if self.min_region_voxels <= 0:
            raise ValueError("min_region_voxels must be positive")


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    maximum = float(values.max()) if values.size else 0.0
    minimum = float(values.min()) if values.size else 0.0
    if maximum - minimum <= 1e-8:
        return np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


def _normalize_attribution(values: np.ndarray) -> np.ndarray:
    """Scale non-negative attribution by its maximum without erasing diffuse support."""
    values = np.maximum(np.asarray(values, dtype=np.float32), 0.0)
    maximum = float(values.max()) if values.size else 0.0
    if maximum <= 1e-8:
        return np.zeros_like(values)
    return values / maximum


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_json_hash(value: Mapping) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_name(value: str) -> str:
    normalized = "".join(char if char.isalnum() or char in "-_" else "_" for char in value)
    return normalized.strip("_") or "unknown"


def frame_of_reference_compatible(source_uid: Optional[str], target_uid: Optional[str]) -> bool:
    """Require explicit matching Frame of Reference UIDs for physical traceback."""
    return bool(source_uid and target_uid and str(source_uid) == str(target_uid))


def _overlap_weight(shape: Sequence[int]) -> np.ndarray:
    """Positive deterministic center weighting that never creates uncovered seams."""
    axes = []
    for size in shape:
        if size <= 1:
            axes.append(np.ones((size,), dtype=np.float32))
            continue
        coordinate = np.linspace(-1.0, 1.0, int(size), dtype=np.float32)
        axes.append(np.maximum(0.05, 1.0 - np.abs(coordinate)))
    return (
        axes[0][:, None, None]
        * axes[1][None, :, None]
        * axes[2][None, None, :]
    )


def stitch_patch_heatmaps(
    patch_heatmaps: Sequence[np.ndarray],
    patch_references: Sequence[Mapping],
    series_shapes: Mapping[str, Sequence[int]],
) -> Dict[str, Dict]:
    """Stitch every patch CAM into complete normalized-series attribution volumes."""
    if len(patch_heatmaps) != len(patch_references):
        raise ValueError("Every contributing patch must have exactly one heatmap")

    accumulators = {
        str(series_id): {
            "sum": np.zeros(tuple(shape), dtype=np.float32),
            "weight": np.zeros(tuple(shape), dtype=np.float32),
            "patch_ids": [],
        }
        for series_id, shape in series_shapes.items()
    }
    for heatmap, patch in zip(patch_heatmaps, patch_references):
        series_id = str(patch["series_id"])
        if series_id not in accumulators:
            raise ValueError(f"Patch references unknown series: {series_id}")
        start = tuple(int(value) for value in patch["start_dhw"])
        end = tuple(int(value) for value in patch["valid_end_dhw"])
        valid_shape = tuple(e - s for s, e in zip(start, end))
        heatmap = np.asarray(heatmap, dtype=np.float32)
        if heatmap.ndim != 3 or any(size <= 0 for size in valid_shape):
            raise ValueError(f"Invalid patch heatmap or extent: {patch.get('patch_id')}")
        if any(actual < required for actual, required in zip(heatmap.shape, valid_shape)):
            raise ValueError(f"Patch heatmap is smaller than its valid extent: {patch.get('patch_id')}")
        valid_heatmap = heatmap[tuple(slice(0, size) for size in valid_shape)]
        weight = _overlap_weight(valid_shape)
        target = tuple(slice(s, e) for s, e in zip(start, end))
        accumulators[series_id]["sum"][target] += valid_heatmap * weight
        accumulators[series_id]["weight"][target] += weight
        accumulators[series_id]["patch_ids"].append(str(patch["patch_id"]))

    stitched = {}
    for series_id, values in accumulators.items():
        if np.any(values["weight"] <= 0):
            raise ValueError(f"Patch CAM stitching left uncovered voxels in {series_id}")
        heatmap = values["sum"] / values["weight"]
        stitched[series_id] = {
            "heatmap": _normalize_attribution(heatmap),
            "patch_ids": values["patch_ids"],
            "coverage_fraction": float(np.mean(values["weight"] > 0)),
        }
    return stitched


def extract_hysteresis_regions(
    heatmap: np.ndarray,
    policy: AttributionThresholdPolicy,
) -> List[Dict]:
    """Retain complete continuation-threshold components that contain seed voxels."""
    policy.validate()
    heatmap = np.asarray(heatmap, dtype=np.float32)
    continuation_labels, component_count = ndimage.label(
        heatmap >= policy.continuation_threshold,
        structure=ndimage.generate_binary_structure(3, 1),
    )
    seed_mask = heatmap >= policy.seed_threshold
    regions = []
    for label_index in range(1, component_count + 1):
        mask = continuation_labels == label_index
        voxel_count = int(mask.sum())
        if voxel_count < policy.min_region_voxels or not np.any(seed_mask & mask):
            continue
        positions = np.where(mask)
        regions.append({
            "region_id": f"region-{len(regions) + 1}",
            "mask": mask,
            "voxel_count": voxel_count,
            "max_attribution": float(heatmap[mask].max()),
            "mean_attribution": float(heatmap[mask].mean()),
            "bounds_dhw": {
                "min": [int(axis.min()) for axis in positions],
                "max": [int(axis.max()) for axis in positions],
            },
        })
    regions.sort(key=lambda item: (-item["max_attribution"], item["region_id"]))
    return regions


class PatchFindingGradCAMPlusPlus:
    """Generate Grad-CAM++ for every patch contributing to one finding scalar."""

    def __init__(self, feature_extractor, finding_classifier, device: str = "cuda"):
        self.feature_extractor = feature_extractor
        self.finding_classifier = finding_classifier
        self.device = device

    @staticmethod
    def _cam(
        activation: torch.Tensor,
        gradient: torch.Tensor,
        target_shape: Sequence[int],
    ) -> torch.Tensor:
        grad_2 = gradient.pow(2)
        grad_3 = gradient.pow(3)
        activation_sum = activation.sum(dim=(2, 3, 4), keepdim=True)
        alpha = grad_2 / (2 * grad_2 + activation_sum * grad_3 + 1e-8)
        weights = (alpha * F.relu(gradient)).sum(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
        return F.interpolate(
            cam,
            size=tuple(int(value) for value in target_shape),
            mode="trilinear",
            align_corners=False,
        ).squeeze(1)

    def generate(
        self,
        model_tensors: Mapping[str, torch.Tensor],
        finding_index: int,
        patch_shape: Sequence[int],
    ) -> Dict:
        """Target exactly one finding and return one combined CAM per valid patch."""
        self.feature_extractor.eval()
        self.finding_classifier.eval()
        lung = model_tensors["lung_window"].to(self.device).detach().requires_grad_(True)
        mediastinum = (
            model_tensors["mediastinum_window"].to(self.device).detach().requires_grad_(True)
        )
        kwargs = {
            key: value.to(self.device)
            for key, value in model_tensors.items()
            if key not in {"lung_window", "mediastinum_window"}
        }
        if lung.shape[0] != 1 or mediastinum.shape[0] != 1:
            raise ValueError("Finding visualization requires exactly one study per request")

        self.feature_extractor.set_visualization_mode(True)
        try:
            self.feature_extractor.zero_grad(set_to_none=True)
            self.finding_classifier.zero_grad(set_to_none=True)
            with torch.enable_grad():
                features = self.feature_extractor(lung, mediastinum, **kwargs)
                score = self.finding_classifier.finding_score(features, finding_index).sum()
                probability = float(torch.sigmoid(score.detach()).item())
                retained = self.feature_extractor.last_patch_feature_maps
                if not retained:
                    raise ValueError("Feature extractor did not retain patch feature maps")
                lung_maps = list(retained["lung"])
                mediastinum_maps = list(retained["mediastinum"])
                if not lung_maps or len(lung_maps) != len(mediastinum_maps):
                    raise ValueError("Every retained lung patch group requires a matching window")
                maps = lung_maps + mediastinum_maps
                gradients = torch.autograd.grad(
                    score,
                    maps,
                    retain_graph=False,
                    create_graph=False,
                    allow_unused=False,
                )
                lung_gradients = gradients[: len(lung_maps)]
                mediastinum_gradients = gradients[len(lung_maps) :]
                patch_cams = []
                for lung_map, lung_gradient, med_map, med_gradient in zip(
                    lung_maps,
                    lung_gradients,
                    mediastinum_maps,
                    mediastinum_gradients,
                ):
                    lung_cam = self._cam(lung_map, lung_gradient, patch_shape)
                    med_cam = self._cam(med_map, med_gradient, patch_shape)
                    patch_cams.extend(
                        ((lung_cam + med_cam) * 0.5).detach().cpu().numpy()
                    )
        finally:
            self.feature_extractor.set_visualization_mode(False)

        valid_patch_count = int(kwargs["patch_mask"].bool().sum().item())
        if len(patch_cams) != valid_patch_count:
            raise ValueError(
                f"Expected CAMs for {valid_patch_count} contributing patches, "
                f"generated {len(patch_cams)}"
            )
        return {
            "finding_index": int(finding_index),
            "finding_probability": probability,
            "patch_heatmaps": patch_cams,
            "contributing_patch_count": valid_patch_count,
        }


def _region_points(
    heatmap: np.ndarray,
    regions: Sequence[Mapping],
    affine: Sequence[Sequence[float]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    affine_array = np.asarray(affine, dtype=np.float64)
    if affine_array.shape != (4, 4):
        raise ValueError("Normalized-series attribution requires a 4x4 patient affine")
    points = []
    scores = []
    region_ids = []
    for region in regions:
        indices = np.argwhere(region["mask"])
        homogeneous = np.concatenate(
            [indices.astype(np.float64), np.ones((indices.shape[0], 1))],
            axis=1,
        )
        points.append((affine_array @ homogeneous.T).T[:, :3])
        scores.append(heatmap[region["mask"]].astype(np.float32))
        region_ids.extend([str(region["region_id"])] * indices.shape[0])
    if not points:
        return np.zeros((0, 3)), np.zeros((0,), dtype=np.float32), []
    return np.concatenate(points), np.concatenate(scores), region_ids


def _slice_geometry(reference: Mapping) -> Optional[Dict]:
    try:
        position = np.asarray(reference["image_position_patient"], dtype=np.float64)
        orientation = np.asarray(reference["image_orientation_patient"], dtype=np.float64)
        spacing = np.asarray(reference["pixel_spacing"], dtype=np.float64)
        row_direction = orientation[:3]
        column_direction = orientation[3:6]
        row_norm = np.linalg.norm(row_direction)
        column_norm = np.linalg.norm(column_direction)
        if row_norm <= 1e-8 or column_norm <= 1e-8:
            return None
        row_direction = row_direction / row_norm
        column_direction = column_direction / column_norm
        normal = np.cross(row_direction, column_direction)
        normal_norm = np.linalg.norm(normal)
        if (
            position.shape != (3,)
            or orientation.shape != (6,)
            or spacing.shape != (2,)
            or normal_norm <= 1e-8
            or not np.all(np.isfinite(position))
            or not np.all(np.isfinite(orientation))
            or not np.all(np.isfinite(spacing))
            or np.any(spacing <= 0)
            or int(reference["rows"]) <= 0
            or int(reference["columns"]) <= 0
        ):
            return None
        normal = normal / normal_norm
        return {
            "position": position,
            "row_direction": row_direction,
            "column_direction": column_direction,
            "normal": normal,
            "row_spacing": float(spacing[0]),
            "column_spacing": float(spacing[1]),
            "rows": int(reference["rows"]),
            "columns": int(reference["columns"]),
            "half_thickness": max(0.05, float(reference.get("slice_thickness", 1.0)) * 0.5),
        }
    except Exception:
        return None


def slice_plane_tolerances(references: Sequence[Mapping]) -> List[float]:
    """Return only numerical tolerance because each raw slice is an exact plane."""
    return [
        PHYSICAL_INTERSECTION_EPSILON_MM if _slice_geometry(reference) is not None else 0.0
        for reference in references
    ]


def project_points_to_raw_slice(
    patient_points: np.ndarray,
    point_scores: np.ndarray,
    reference: Mapping,
    plane_tolerance: Optional[float] = None,
    source_voxel_vectors: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Project physical attribution points into one compatible raw DICOM image."""
    geometry = _slice_geometry(reference)
    if geometry is None or patient_points.size == 0:
        return None
    if len(patient_points) != len(point_scores):
        raise ValueError("Physical attribution points and scores must have equal length")
    source_half_extent = 0.0
    if source_voxel_vectors is not None:
        vectors = np.asarray(source_voxel_vectors, dtype=np.float64)
        if vectors.shape != (3, 3) or not np.all(np.isfinite(vectors)):
            raise ValueError("Source voxel vectors must be a 3x3 physical transform")
        source_half_extent = 0.5 * float(
            np.abs(geometry["normal"] @ vectors).sum()
        )
    delta = patient_points - geometry["position"]
    plane_distance = np.abs(delta @ geometry["normal"])
    selected = plane_distance <= (
        float(
            PHYSICAL_INTERSECTION_EPSILON_MM
            if plane_tolerance is None
            else plane_tolerance
        )
        + source_half_extent
    )
    if not np.any(selected):
        return None
    delta = delta[selected]
    scores = point_scores[selected]
    rows = np.rint(delta @ geometry["column_direction"] / geometry["row_spacing"]).astype(int)
    columns = np.rint(delta @ geometry["row_direction"] / geometry["column_spacing"]).astype(int)
    inside = (
        (rows >= 0)
        & (rows < geometry["rows"])
        & (columns >= 0)
        & (columns < geometry["columns"])
    )
    if not np.any(inside):
        return None
    heatmap = np.zeros((geometry["rows"], geometry["columns"]), dtype=np.float32)
    np.maximum.at(heatmap, (rows[inside], columns[inside]), scores[inside])
    return ndimage.maximum_filter(heatmap, size=3)


def _attribution_boxes(mask: np.ndarray) -> List[Dict]:
    labels, count = ndimage.label(mask)
    boxes = []
    for label_index in range(1, count + 1):
        rows, columns = np.where(labels == label_index)
        if rows.size == 0:
            continue
        boxes.append({
            "label": "AI attribution region",
            "x_min": int(columns.min()),
            "y_min": int(rows.min()),
            "x_max": int(columns.max()),
            "y_max": int(rows.max()),
        })
    return boxes


def _save_slice_artifacts(
    reference: Mapping,
    heatmap: np.ndarray,
    output_dir: Path,
    continuation_threshold: float,
) -> Dict:
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError("pydicom is required to render raw-slice visualizations") from exc

    source_path = Path(str(reference["path"]))
    dataset = pydicom.dcmread(str(source_path), force=True)
    image = dataset.pixel_array.astype(np.float32)
    if image.ndim != 2 or image.shape != heatmap.shape:
        raise ValueError(f"Raw slice geometry does not match attribution map: {source_path}")
    image = _normalize(image)
    heatmap = _normalize_attribution(heatmap)
    mask = heatmap >= continuation_threshold
    heatmap_rgb = np.zeros((*heatmap.shape, 3), dtype=np.float32)
    heatmap_rgb[..., 0] = heatmap
    heatmap_rgb[..., 1] = np.sqrt(heatmap) * (1.0 - heatmap)
    base_rgb = np.stack([image, image, image], axis=-1)
    overlay = base_rgb.copy()
    overlay[mask] = 0.4 * base_rgb[mask] + 0.6 * heatmap_rgb[mask]

    uid = _safe_name(str(reference.get("sop_instance_uid") or source_path.stem))
    heatmap_path = output_dir / f"{uid}.heatmap.png"
    overlay_path = output_dir / f"{uid}.overlay.png"
    Image.fromarray(np.uint8(np.clip(heatmap_rgb, 0, 1) * 255)).save(heatmap_path)
    Image.fromarray(np.uint8(np.clip(overlay, 0, 1) * 255)).save(overlay_path)
    return {
        "heatmap_path": str(heatmap_path),
        "overlay_path": str(overlay_path),
        "heatmap_sha256": _sha256_file(heatmap_path),
        "overlay_sha256": _sha256_file(overlay_path),
        "attribution_boxes": _attribution_boxes(mask),
    }


class FindingVisualizationService:
    """Generate, cache, and optionally queue complete per-finding slice manifests."""

    def __init__(
        self,
        feature_extractor,
        finding_classifier,
        cache_dir: Path,
        model_version: str,
        source_release: Optional[str] = None,
        device: str = "cuda",
        policy: Optional[AttributionThresholdPolicy] = None,
        cleanup_after_days: int = 30,
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.model_version = str(model_version)
        self.source_release = str(source_release or model_version)
        self.policy = policy or AttributionThresholdPolicy()
        self.policy.validate()
        self.cleanup_after_days = max(1, int(cleanup_after_days))
        self.gradcam = PatchFindingGradCAMPlusPlus(
            feature_extractor,
            finding_classifier,
            device=device,
        )
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="finding-viz")
        self.jobs: Dict[str, Future] = {}
        self.model_lock = RLock()

    @staticmethod
    def _json_write(path: Path, value: Mapping) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2, default=str), encoding="utf-8")
        temporary.replace(path)

    def cleanup_stale(self) -> None:
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.cleanup_after_days)
        for path in self.cache_dir.glob("*/*"):
            try:
                modified = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
                if modified < cutoff:
                    shutil.rmtree(path, ignore_errors=True)
            except OSError:
                continue

    def submit_case(self, **kwargs) -> List[Dict]:
        """Queue case visualization and return stable job references immediately."""
        findings = list(kwargs["findings"])
        case_id = str(kwargs["case_manifest"]["case_id"])
        job_id = _stable_json_hash({
            "case_id": case_id,
            "finding_ids": [finding["finding_id"] for finding in findings],
            "model_version": self.model_version,
            "policy": asdict(self.policy),
        })
        references = []
        for finding in findings:
            manifest_path = self._manifest_path(case_id, finding["finding_id"])
            self._json_write(manifest_path, {
                "schema_name": VISUALIZATION_SCHEMA_NAME,
                "schema_version": VISUALIZATION_SCHEMA_VERSION,
                "finding_id": finding["finding_id"],
                "status": "queued",
                "job_id": job_id,
                "queued_at": datetime.now(timezone.utc).isoformat(),
            })
            references.append({
                "finding_id": finding["finding_id"],
                "status": "queued",
                "job_id": job_id,
                "manifest_path": str(manifest_path),
            })
        future = self.executor.submit(self.generate_case, **kwargs)
        self.jobs[job_id] = future
        return references

    def job_status(self, job_id: str) -> Dict:
        """Return progress for an asynchronous case visualization job."""
        future = self.jobs.get(job_id)
        if future is None:
            return {"job_id": job_id, "status": "unknown"}
        if not future.done():
            return {
                "job_id": job_id,
                "status": "running" if future.running() else "queued",
            }
        try:
            items = future.result()
        except Exception as exc:
            return {"job_id": job_id, "status": "failed", "error": str(exc)}
        return {
            "job_id": job_id,
            "status": (
                "complete"
                if all(item.get("status") == "complete" for item in items)
                else "completed_with_failures"
            ),
            "items": items,
        }

    def _manifest_path(self, case_id: str, finding_id: str) -> Path:
        return (
            self.cache_dir
            / _safe_name(case_id)
            / _safe_name(self.model_version)
            / _safe_name(finding_id)
            / "manifest.json"
        )

    @staticmethod
    def _cached_manifest_valid(manifest: Mapping) -> bool:
        if "series" not in manifest:
            return False
        for series in manifest.get("series", []):
            for slice_record in series.get("slices", []):
                if not slice_record.get("has_attribution"):
                    continue
                for path_key, hash_key in (
                    ("heatmap_path", "heatmap_sha256"),
                    ("overlay_path", "overlay_sha256"),
                ):
                    path = Path(str(slice_record.get(path_key, "")))
                    if not path.is_file() or _sha256_file(path) != slice_record.get(hash_key):
                        return False
        return True

    @staticmethod
    def _validate_case_geometry(case_manifest: Mapping) -> None:
        series_records = case_manifest.get("series", [])
        if not series_records:
            raise ValueError("Case manifest has no source series")
        for series in series_records:
            series_id = series.get("series_id")
            transform = series.get("transform", {})
            affine = np.asarray(transform.get("normalized_dhw_to_patient_affine"))
            if affine.shape != (4, 4) or not np.all(np.isfinite(affine)):
                raise ValueError(f"Series {series_id} is missing a physical attribution affine")
            frame_uid = transform.get("frame_of_reference_uid")
            if not frame_uid:
                raise ValueError(f"Series {series_id} is missing a frame of reference UID")
            references = series.get("source_slice_references", [])
            if not references:
                raise ValueError(f"Series {series_id} has no raw slice references")
            for reference in references:
                if (
                    not reference.get("sop_instance_uid")
                    or not reference.get("series_instance_uid")
                    or not frame_of_reference_compatible(
                        reference.get("frame_of_reference_uid"),
                        frame_uid,
                    )
                    or _slice_geometry(reference) is None
                ):
                    raise ValueError(
                        f"Series {series_id} has raw slices without required physical geometry"
                    )

    def generate_case(
        self,
        model_tensors: Mapping[str, torch.Tensor],
        patch_references: Sequence[Mapping],
        case_manifest: Mapping,
        findings: Sequence[Mapping],
        finding_names: Sequence[str],
        patch_shape: Sequence[int],
    ) -> List[Dict]:
        """Synchronously generate independent visualization artifacts for each finding."""
        self.cleanup_stale()
        findings = list(findings)
        if not findings:
            return []
        try:
            self._validate_case_geometry(case_manifest)
        except Exception as exc:
            return [
                self._write_preflight_failure(case_manifest, finding, exc)
                for finding in findings
            ]
        finding_index = {
            str(name).lower().replace("_", " "): index
            for index, name in enumerate(finding_names)
        }
        outputs = []
        for finding in findings:
            name = str(finding.get("finding", finding.get("text", ""))).lower().strip(" .")
            index = finding_index.get(name.replace("_", " "))
            if index is None:
                outputs.append(self._write_preflight_failure(
                    case_manifest,
                    finding,
                    ValueError(f"Finding is missing from the model registry: {name}"),
                ))
                continue
            outputs.append(self._generate_finding(
                model_tensors=model_tensors,
                patch_references=patch_references,
                case_manifest=case_manifest,
                finding=finding,
                finding_index=index,
                patch_shape=patch_shape,
            ))
        return outputs

    def _write_preflight_failure(
        self,
        case_manifest: Mapping,
        finding: Mapping,
        error: Exception,
    ) -> Dict:
        finding_id = str(finding.get("finding_id", "unknown"))
        manifest_path = self._manifest_path(str(case_manifest.get("case_id", "unknown")), finding_id)
        manifest = {
            "schema_name": VISUALIZATION_SCHEMA_NAME,
            "schema_version": VISUALIZATION_SCHEMA_VERSION,
            "finding_id": finding_id,
            "finding_assertion": finding.get("assertion"),
            "finding_confidence": finding.get("confidence"),
            "status": "failed",
            "error": str(error),
            "model_version": self.model_version,
            "source_release": self.source_release,
            "failed_at": datetime.now(timezone.utc).isoformat(),
        }
        self._json_write(manifest_path, manifest)
        return {
            "finding_id": finding_id,
            "status": "failed",
            "manifest_path": str(manifest_path),
            "error": str(error),
        }

    def _generate_finding(
        self,
        model_tensors: Mapping[str, torch.Tensor],
        patch_references: Sequence[Mapping],
        case_manifest: Mapping,
        finding: Mapping,
        finding_index: int,
        patch_shape: Sequence[int],
    ) -> Dict:
        case_id = str(case_manifest["case_id"])
        finding_id = str(finding["finding_id"])
        manifest_path = self._manifest_path(case_id, finding_id)
        output_dir = manifest_path.parent
        fingerprint = _stable_json_hash({
            "case_manifest": case_manifest,
            "finding": finding,
            "model_version": self.model_version,
            "policy": asdict(self.policy),
            "patch_ids": [patch["patch_id"] for patch in patch_references],
        })
        if manifest_path.exists():
            cached = json.loads(manifest_path.read_text(encoding="utf-8"))
            if (
                cached.get("input_fingerprint") == fingerprint
                and cached.get("status") == "complete"
                and self._cached_manifest_valid(cached)
            ):
                return {
                    "finding_id": finding_id,
                    "status": "complete",
                    "manifest_path": str(manifest_path),
                    "cached": True,
                }
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        running = {
            "schema_name": VISUALIZATION_SCHEMA_NAME,
            "schema_version": VISUALIZATION_SCHEMA_VERSION,
            "finding_id": finding_id,
            "status": "running",
            "input_fingerprint": fingerprint,
        }
        self._json_write(manifest_path, running)
        try:
            with self.model_lock:
                generated = self.gradcam.generate(model_tensors, finding_index, patch_shape)
            series_shapes = {
                str(series["series_id"]): series["normalized_shape_dhw"]
                for series in case_manifest["series"]
            }
            stitched = stitch_patch_heatmaps(
                generated["patch_heatmaps"],
                patch_references,
                series_shapes,
            )
            point_groups = []
            region_records = {}
            for series in case_manifest["series"]:
                series_id = str(series["series_id"])
                heatmap = stitched[series_id]["heatmap"]
                regions = extract_hysteresis_regions(heatmap, self.policy)
                affine = series.get("transform", {}).get("normalized_dhw_to_patient_affine")
                points, scores, region_ids = _region_points(heatmap, regions, affine)
                point_groups.append({
                    "series_id": series_id,
                    "frame_of_reference_uid": series.get("transform", {}).get(
                        "frame_of_reference_uid"
                    ),
                    "points": points,
                    "scores": scores,
                    "source_voxel_vectors": np.asarray(
                        affine,
                        dtype=np.float64,
                    )[:3, :3],
                })
                region_records[series_id] = []
                for region in regions:
                    record = {
                        key: value for key, value in region.items() if key != "mask"
                    }
                    region_points = points[
                        np.asarray(region_ids) == str(region["region_id"])
                    ]
                    record["patient_bounds_xyz"] = {
                        "min": region_points.min(axis=0).tolist(),
                        "max": region_points.max(axis=0).tolist(),
                    }
                    region_records[series_id].append(record)

            series_outputs = []
            for target_series in case_manifest["series"]:
                target_frame = target_series.get("transform", {}).get("frame_of_reference_uid")
                compatible = [
                    group
                    for group in point_groups
                    if frame_of_reference_compatible(
                        group["frame_of_reference_uid"],
                        target_frame,
                    )
                ]
                slices = []
                target_references = target_series.get("source_slice_references", [])
                tolerances = slice_plane_tolerances(target_references)
                for reference, tolerance in zip(target_references, tolerances):
                    reference_frame = reference.get("frame_of_reference_uid")
                    reference_compatible = [
                        group
                        for group in compatible
                        if frame_of_reference_compatible(
                            group["frame_of_reference_uid"],
                            reference_frame,
                        )
                    ]
                    heatmaps = [
                        project_points_to_raw_slice(
                            group["points"],
                            group["scores"],
                            reference,
                            plane_tolerance=tolerance,
                            source_voxel_vectors=group["source_voxel_vectors"],
                        )
                        for group in reference_compatible
                    ]
                    heatmaps = [heatmap for heatmap in heatmaps if heatmap is not None]
                    combined = np.maximum.reduce(heatmaps) if heatmaps else None
                    slice_record = {
                        "sop_instance_uid": reference.get("sop_instance_uid"),
                        "study_instance_uid": reference.get("study_instance_uid"),
                        "series_instance_uid": reference.get("series_instance_uid"),
                        "frame_of_reference_uid": reference_frame,
                        "instance_number": reference.get("instance_number"),
                        "path": reference.get("path"),
                        "image_position_patient": reference.get("image_position_patient"),
                        "image_orientation_patient": reference.get("image_orientation_patient"),
                        "pixel_spacing": reference.get("pixel_spacing"),
                        "rows": reference.get("rows"),
                        "columns": reference.get("columns"),
                        "plane_tolerance_mm": float(tolerance),
                        "has_attribution": combined is not None,
                        "status": "rendered" if combined is not None else "not_attributed",
                        "attribution_score": float(combined.max()) if combined is not None else 0.0,
                        "heatmap_path": None,
                        "overlay_path": None,
                        "attribution_boxes": [],
                    }
                    if combined is not None:
                        slice_output_dir = (
                            output_dir / _safe_name(str(target_series["series_id"]))
                        )
                        slice_output_dir.mkdir(parents=True, exist_ok=True)
                        slice_record.update(_save_slice_artifacts(
                            reference,
                            combined,
                            slice_output_dir,
                            self.policy.continuation_threshold,
                        ))
                    slices.append(slice_record)
                series_outputs.append({
                    "series_id": target_series["series_id"],
                    "frame_of_reference_uid": target_frame,
                    "normalized_dhw_to_patient_affine": target_series.get(
                        "transform", {}
                    ).get("normalized_dhw_to_patient_affine"),
                    "compatible_source_series_ids": [
                        group["series_id"] for group in compatible
                    ],
                    "regions": region_records.get(str(target_series["series_id"]), []),
                    "patch_ids": stitched[str(target_series["series_id"])]["patch_ids"],
                    "stitch_coverage_fraction": stitched[str(target_series["series_id"])][
                        "coverage_fraction"
                    ],
                    "slices": slices,
                })

            manifest = {
                "schema_name": VISUALIZATION_SCHEMA_NAME,
                "schema_version": VISUALIZATION_SCHEMA_VERSION,
                "status": "complete",
                "finding_id": finding_id,
                "concept_id": finding.get("concept_id"),
                "finding_assertion": finding.get("assertion"),
                "finding_confidence": float(finding.get("confidence", generated["finding_probability"])),
                "visualization_method": "gradcam++",
                "visualization_claim": "AI attribution region",
                "attributed_windows": ["lung", "mediastinum"],
                "gradcam_config": {
                    "target": "finding_scalar",
                    "patch_shape_dhw": [int(value) for value in patch_shape],
                    "windows": ["lung", "mediastinum"],
                    "stitch_weighting": "positive_triangular_v1",
                },
                "threshold_policy_version": self.policy.version,
                "threshold_policy": asdict(self.policy),
                "source_release": self.source_release,
                "model_version": self.model_version,
                "case_id": case_id,
                "input_fingerprint": fingerprint,
                "contributing_patch_count": generated["contributing_patch_count"],
                "series": series_outputs,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
            self._json_write(manifest_path, manifest)
            return {
                "finding_id": finding_id,
                "status": "complete",
                "manifest_path": str(manifest_path),
                "cached": False,
            }
        except Exception as exc:
            failed = {
                **running,
                "status": "failed",
                "error": str(exc),
                "failed_at": datetime.now(timezone.utc).isoformat(),
            }
            self._json_write(manifest_path, failed)
            logger.exception("Finding visualization failed for %s", finding_id)
            return {
                "finding_id": finding_id,
                "status": "failed",
                "manifest_path": str(manifest_path),
                "error": str(exc),
            }
