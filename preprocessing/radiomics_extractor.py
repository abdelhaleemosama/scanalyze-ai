"""
Radiomics feature extraction using TotalSegmentator + pyradiomics.

Legacy NPZ pipeline:
  1. TotalSegmentator segments the CT into per-organ masks (lung lobes, heart,
     aorta, trachea, esophagus, pulmonary artery, pleural effusion, spine)
  2. pyradiomics extracts ~107 features per organ mask
  3. All organ vectors are concatenated and padded/trimmed to FEATURE_DIM (1500)

The full-coverage case-package path uses ``extract_named`` instead. That strict
path preserves semantic feature/anatomy IDs and never uses fallback vectors.

Fallback chain (each level activates when the previous is unavailable):
  Level 1 — TotalSegmentator + pyradiomics   (full quality, ~2 min/case on GPU)
  Level 2 — HU-threshold masks + pyradiomics (good quality, no GPU needed)
  Level 3 — Pure numpy/scipy implementation  (always works, no dependencies)

Install:
  pip install TotalSegmentator pyradiomics SimpleITK
  # OR if pyradiomics fails on Python 3.12:
  pip install pyradiomics-fix --no-build-isolation
"""

import logging
import os
import tempfile
import hashlib
import json
from importlib import metadata as package_metadata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .radiomics_schema import RadiomicsRecord

logger = logging.getLogger(__name__)

# ── Optional imports ───────────────────────────────────────────────────────────
try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

try:
    from radiomics import featureextractor as _pyrad_extractor
    HAS_PYRADIOMICS = True
except ImportError:
    HAS_PYRADIOMICS = False

try:
    from totalsegmentator.python_api import totalsegmentator
    HAS_TOTALSEG = True
except ImportError:
    HAS_TOTALSEG = False

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

# ── Constants ──────────────────────────────────────────────────────────────────
FEATURE_DIM = 1500

# Chest CT organs relevant to pulmonary pathology.
# TotalSegmentator task="total" produces these label names.
CHEST_ORGANS: List[str] = [
    "lung_upper_lobe_left",
    "lung_lower_lobe_left",
    "lung_upper_lobe_right",
    "lung_middle_lobe_right",
    "lung_lower_lobe_right",
    "heart",
    "aorta",
    "pulmonary_artery",
    "trachea",
    "esophagus",
]

# Fallback HU ranges for threshold-based segmentation when TotalSegmentator
# is unavailable. Each entry: (lower_HU, upper_HU)
_HU_RANGES: Dict[str, Tuple[float, float]] = {
    "lung":         (-1000, -400),
    "soft_tissue":  (-100,   200),
    "mediastinum":  (-50,    300),
    "bone":         (400,   3000),
}

# pyradiomics settings — matches what TotalSegmentator --statistics uses
_PYRAD_SETTINGS = {
    "binWidth": 25,
    "resampledPixelSpacing": None,   # we resample beforehand
    "interpolator": "sitkBSpline",
    "verbose": False,
    "geometryTolerance": 1e-6,
}

_PYRAD_FEATURE_CLASSES = [
    "firstorder",
    "shape",
    "glcm",
    "gldm",
    "glrlm",
    "glszm",
    "ngtdm",
]

# ── Pure numpy fallback constants ──────────────────────────────────────────────
_N_BINS = 32
_EPS    = 1e-10


def _package_version(name: str) -> Optional[str]:
    try:
        return package_metadata.version(name)
    except package_metadata.PackageNotFoundError:
        return None


def named_extraction_config(
    spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
    fast_totalseg: bool = True,
) -> Dict:
    """Return the pinned semantic extraction contract."""
    return {
        "schema": "named_radiomics_v1",
        "mask_source": "TotalSegmentator:total",
        "totalsegmentator_fast": bool(fast_totalseg),
        "target_spacing_dhw": [float(value) for value in spacing],
        "representative_policy": "first_ranked_accepted_series",
        "representative_crop_mm": 300.0,
        "anatomies": CHEST_ORGANS,
        "pyradiomics_settings": _PYRAD_SETTINGS,
        "pyradiomics_feature_classes": _PYRAD_FEATURE_CLASSES,
        "minimum_mask_voxels": 100,
        "software_versions": {
            "pyradiomics": _package_version("pyradiomics"),
            "TotalSegmentator": _package_version("TotalSegmentator"),
            "SimpleITK": _package_version("SimpleITK"),
        },
    }


def named_extraction_config_hash(
    spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
    fast_totalseg: bool = True,
) -> str:
    payload = json.dumps(
        named_extraction_config(spacing, fast_totalseg),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ══════════════════════════════════════════════════════════════════════════════
# Level 1 — TotalSegmentator segmentation
# ══════════════════════════════════════════════════════════════════════════════

def _crop_to_chest(
    volume_hu: np.ndarray,
    spacing: Tuple[float, float, float],
    target_mm: float = 300.0,
) -> Tuple[np.ndarray, int]:
    """
    Crop axial slices to the chest region to reduce memory usage.
    Keeps the central `target_mm` mm of the volume in the Z axis.
    Returns (cropped_volume, z_start_index).
    """
    D = volume_hu.shape[0]
    z_mm = D * spacing[0]
    if z_mm <= target_mm:
        return volume_hu, 0
    keep_slices = int(target_mm / spacing[0])
    z_start = max(0, (D - keep_slices) // 2)
    z_end = min(D, z_start + keep_slices)
    return volume_hu[z_start:z_end], z_start


def segment_with_totalsegmentator(
    volume_hu: np.ndarray,
    spacing: Tuple[float, float, float],
    fast: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Run TotalSegmentator on a CT volume and return per-organ binary masks.

    Args:
        volume_hu: (D, H, W) HU array
        spacing:   voxel spacing (z, y, x) in mm
        fast:      use fast mode (3mm resolution) — recommended for Colab T4

    Returns:
        Dict mapping organ name → binary mask (same shape as volume_hu)
        Empty dict if TotalSegmentator is unavailable or fails.
    """
    if not HAS_TOTALSEG or not HAS_SITK:
        return {}

    try:
        with tempfile.TemporaryDirectory() as tmp:
            input_path  = Path(tmp) / "input.nii.gz"
            output_path = Path(tmp) / "segmentations"
            output_path.mkdir()

            # Crop to chest region to reduce memory (346-slice volumes → ~150 slices)
            vol_crop, _ = _crop_to_chest(volume_hu, spacing, target_mm=300.0)

            # Write volume as NIfTI
            img = sitk.GetImageFromArray(vol_crop.astype(np.float32))
            img.SetSpacing((float(spacing[2]), float(spacing[1]), float(spacing[0])))
            sitk.WriteImage(img, str(input_path))

            # Run TotalSegmentator
            # nr_thr_resamp=1, nr_thr_saving=1: avoid multiprocessing OOM on Colab
            totalsegmentator(
                input=str(input_path),
                output=str(output_path),
                task="total",
                fast=fast,
                quiet=True,
                statistics=False,   # we run pyradiomics ourselves per organ
                nr_thr_resamp=1,
                nr_thr_saving=1,
            )

            # Load per-organ masks
            masks: Dict[str, np.ndarray] = {}
            for organ in CHEST_ORGANS:
                seg_file = output_path / f"{organ}.nii.gz"
                if seg_file.exists():
                    seg_img = sitk.ReadImage(str(seg_file))
                    mask = sitk.GetArrayFromImage(seg_img).astype(np.uint8)
                    if mask.shape == vol_crop.shape and mask.sum() > 0:
                        masks[organ] = mask
                        logger.debug(f"  TotalSeg: {organ} — {mask.sum()} voxels")
                    else:
                        logger.debug(f"  TotalSeg: {organ} — empty or shape mismatch, skipping")

            logger.info(f"TotalSegmentator: segmented {len(masks)}/{len(CHEST_ORGANS)} organs")
            return masks

    except Exception as e:
        logger.warning(f"TotalSegmentator failed: {e}")
        return {}


# ══════════════════════════════════════════════════════════════════════════════
# Level 2 — HU-threshold fallback masks
# ══════════════════════════════════════════════════════════════════════════════

def create_lung_mask(volume: np.ndarray, hu_threshold: float = -400) -> np.ndarray:
    """Whole-lung mask via HU thresholding + morphological cleanup."""
    mask = volume < hu_threshold
    if HAS_SCIPY:
        mask = ndimage.binary_fill_holes(mask)
        mask = ndimage.binary_opening(mask, iterations=2)
        mask = ndimage.binary_closing(mask, iterations=2)
    return mask.astype(np.uint8)


def _threshold_masks(volume_hu: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Build coarse organ masks from HU thresholds when TotalSegmentator
    is unavailable. Returns a dict of region_name → binary mask.
    """
    masks: Dict[str, np.ndarray] = {}
    for name, (lo, hi) in _HU_RANGES.items():
        mask = ((volume_hu >= lo) & (volume_hu <= hi)).astype(np.uint8)
        if HAS_SCIPY:
            mask = ndimage.binary_opening(mask, iterations=1).astype(np.uint8)
        if mask.sum() > 100:
            masks[name] = mask
    # Also add whole-lung specifically
    lung = create_lung_mask(volume_hu)
    if lung.sum() > 100:
        masks["lung"] = lung
    return masks


# ══════════════════════════════════════════════════════════════════════════════
# pyradiomics extraction (Levels 1 & 2)
# ══════════════════════════════════════════════════════════════════════════════

def _build_pyrad_extractor():
    """Build and return a configured pyradiomics extractor."""
    extractor = _pyrad_extractor.RadiomicsFeatureExtractor(**_PYRAD_SETTINGS)
    extractor.disableAllFeatures()
    for fc in _PYRAD_FEATURE_CLASSES:
        extractor.enableFeatureClassByName(fc)
    return extractor


def _pyrad_extract_organ(
    extractor,
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing: Tuple[float, float, float],
) -> np.ndarray:
    """
    Run pyradiomics on one organ mask. Returns a float32 feature vector.
    Returns zeros on failure.
    """
    if not HAS_SITK:
        return np.array([], dtype=np.float32)
    try:
        img_sitk  = sitk.GetImageFromArray(volume_hu.astype(np.float32))
        mask_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
        img_sitk.SetSpacing( (float(spacing[2]), float(spacing[1]), float(spacing[0])))
        mask_sitk.SetSpacing((float(spacing[2]), float(spacing[1]), float(spacing[0])))

        result = extractor.execute(img_sitk, mask_sitk, label=1)
        feats = []
        for key, val in result.items():
            if not key.startswith("diagnostics_"):
                try:
                    feats.append(float(val))
                except (TypeError, ValueError):
                    pass
        return np.array(feats, dtype=np.float32)

    except Exception as e:
        logger.debug(f"pyradiomics organ extraction failed: {e}")
        return np.array([], dtype=np.float32)


def _pyrad_extract_organ_named(
    extractor,
    series_id: str,
    anatomy_id: str,
    volume_hu: np.ndarray,
    mask: np.ndarray,
    spacing: Tuple[float, float, float],
    config_hash: str,
) -> List[RadiomicsRecord]:
    """Extract finite measurements while preserving pyradiomics feature names."""
    if not HAS_SITK:
        return [RadiomicsRecord(
            series_id=series_id,
            anatomy_id=anatomy_id,
            feature_id="__availability__",
            value=None,
            availability="unavailable",
            quality_status="extraction_failed",
            extraction_config_hash=config_hash,
        )]
    try:
        image = sitk.GetImageFromArray(volume_hu.astype(np.float32))
        mask_image = sitk.GetImageFromArray(mask.astype(np.uint8))
        spacing_xyz = (float(spacing[2]), float(spacing[1]), float(spacing[0]))
        image.SetSpacing(spacing_xyz)
        mask_image.SetSpacing(spacing_xyz)
        result = extractor.execute(image, mask_image, label=1)
        records = []
        for key, value in sorted(result.items()):
            if key.startswith("diagnostics_"):
                continue
            try:
                measurement = float(value)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(measurement):
                continue
            records.append(RadiomicsRecord(
                series_id=series_id,
                anatomy_id=anatomy_id,
                feature_id=f"pyradiomics:{key}",
                value=measurement,
                availability="available",
                quality_status="passed",
                extraction_config_hash=config_hash,
            ))
        if records:
            return records
    except Exception as exc:
        logger.warning("Named pyradiomics extraction failed for %s: %s", anatomy_id, exc)
    return [RadiomicsRecord(
        series_id=series_id,
        anatomy_id=anatomy_id,
        feature_id="__availability__",
        value=None,
        availability="unavailable",
        quality_status="extraction_failed",
        extraction_config_hash=config_hash,
    )]

def _extract_with_pyradiomics(
    volume_hu: np.ndarray,
    masks: Dict[str, np.ndarray],
    spacing: Tuple[float, float, float],
) -> np.ndarray:
    """
    Extract pyradiomics features for all organs and concatenate.
    Returns a float32 vector padded/trimmed to FEATURE_DIM.
    """
    extractor = _build_pyrad_extractor()
    all_feats: List[np.ndarray] = []

    for organ_name, mask in masks.items():
        feats = _pyrad_extract_organ(extractor, volume_hu, mask, spacing)
        if len(feats) > 0:
            all_feats.append(feats)
            logger.debug(f"  pyradiomics {organ_name}: {len(feats)} features")
        else:
            logger.debug(f"  pyradiomics {organ_name}: failed, skipping")

    if not all_feats:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    combined = np.concatenate(all_feats)
    combined = np.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0)
    return _pad_or_tile(combined, FEATURE_DIM)


# ══════════════════════════════════════════════════════════════════════════════
# Level 3 — Pure numpy/scipy fallback
# ══════════════════════════════════════════════════════════════════════════════

def _quantise(vol: np.ndarray, n_bins: int = _N_BINS) -> np.ndarray:
    mn, mx = vol.min(), vol.max()
    if mx == mn:
        return np.ones_like(vol, dtype=np.int32)
    return np.clip(((vol - mn) / (mx - mn) * (n_bins - 1)).astype(np.int32), 0, n_bins - 1)


def _first_order(voxels: np.ndarray) -> np.ndarray:
    v = voxels.astype(np.float64)
    n, mean = len(v), v.mean()
    std = v.std() + _EPS
    return np.array([
        mean, v.var(), std, float(np.median(v)),
        float(v.min()), float(v.max()), float(v.max() - v.min()),
        float(np.percentile(v, 10)), float(np.percentile(v, 90)),
        float(np.percentile(v, 90) - np.percentile(v, 10)),
        float(np.mean(np.abs(v - mean))),
        float(np.sum((v - mean)**3) / (n * std**3)),
        float(np.sum((v - mean)**4) / (n * std**4)),
        float(np.sqrt(np.mean(v**2))),
        float(-(v / (v.sum() + _EPS) * np.log2(v / (v.sum() + _EPS) + _EPS)).sum()),
        float(np.percentile(v, 75) - np.percentile(v, 25)),
        float(np.mean(v > mean)),
        float(np.sum(np.abs(np.diff(v)))),
    ], dtype=np.float32)


def _shape_features(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if len(coords) == 0:
        return np.zeros(10, dtype=np.float32)
    volume = float(mask.sum())
    gz, gy, gx = np.gradient(mask.astype(np.float32))
    surface = float(np.sum(np.sqrt(gz**2 + gy**2 + gx**2))) + _EPS
    extents = (coords.max(axis=0) - coords.min(axis=0) + 1).astype(float)
    bb_vol  = float(np.prod(extents)) + _EPS
    centered = (coords - coords.mean(axis=0)).astype(np.float64)
    cov = np.cov(centered.T) if len(coords) > 3 else np.eye(3)
    try:
        eigvals = np.maximum(np.sort(np.linalg.eigvalsh(cov))[::-1], _EPS)
    except Exception:
        eigvals = np.ones(3)
    return np.array([
        volume, surface, surface / (volume + _EPS),
        (36 * np.pi * volume**2) / (surface**3 + _EPS),
        volume / bb_vol,
        float(eigvals[0]), float(eigvals[1]), float(eigvals[2]),
        float(eigvals[1] / (eigvals[0] + _EPS)),
        float(eigvals[2] / (eigvals[0] + _EPS)),
    ], dtype=np.float32)


def _glcm_features(q: np.ndarray, n_bins: int = _N_BINS) -> np.ndarray:
    # 13 directions (pyradiomics standard)
    directions = [
        (0,0,1),(0,1,0),(1,0,0),
        (0,1,1),(0,1,-1),(1,0,1),(1,0,-1),(1,1,0),(1,-1,0),
        (1,1,1),(1,1,-1),(1,-1,1),(1,-1,-1),
    ]
    all_feats = []
    for dz, dy, dx in directions:
        glcm = np.zeros((n_bins, n_bins), dtype=np.float64)
        t = np.roll(q, (dz, dy, dx), axis=(0, 1, 2))
        np.add.at(glcm, (q.ravel(), t.ravel()), 1)
        glcm = (glcm + glcm.T)
        glcm /= (glcm.sum() + _EPS)
        i = np.arange(n_bins)[:, None]
        j = np.arange(n_bins)[None, :]
        mu_i = (i * glcm).sum(); mu_j = (j * glcm).sum()
        si = np.sqrt(((i - mu_i)**2 * glcm).sum()) + _EPS
        sj = np.sqrt(((j - mu_j)**2 * glcm).sum()) + _EPS
        all_feats.extend([
            float(((i-j)**2 * glcm).sum()),                          # contrast
            float((np.abs(i-j) * glcm).sum()),                       # dissimilarity
            float((glcm / (1+(i-j)**2)).sum()),                       # homogeneity
            float((glcm**2).sum()),                                   # energy/ASM
            float(((i-mu_i)*(j-mu_j)*glcm).sum() / (si*sj)),        # correlation
            float(-(glcm * np.log2(glcm + _EPS)).sum()),             # entropy
            float((glcm.max())),                                      # max prob
            float(((i+j)*glcm).sum()),                               # sum average
        ])
    return np.array(all_feats, dtype=np.float32)


def _glrlm_features(q: np.ndarray, n_bins: int = _N_BINS) -> np.ndarray:
    D, H, W = q.shape
    max_run = max(D, H, W)
    glrlm = np.zeros((n_bins, max_run), dtype=np.float64)
    for d in range(D):
        row = q[d].ravel()
        i = 0
        while i < len(row):
            val, run = row[i], 1
            while i + run < len(row) and row[i + run] == val:
                run += 1
            glrlm[val, run - 1] += 1
            i += run
    nr = glrlm.sum() + _EPS
    p = glrlm / nr
    i_idx = np.arange(n_bins)[:, None]
    j_idx = np.arange(1, max_run + 1)[None, :]
    return np.array([
        float((p / (j_idx**2 + _EPS)).sum()),
        float((p * j_idx**2).sum()),
        float((glrlm.sum(axis=1)**2).sum()) / nr,
        float((glrlm.sum(axis=0)**2).sum()) / nr,
        nr / (D * H * W + _EPS),
        float(-(p * np.log2(p + _EPS)).sum()),
    ], dtype=np.float32)


def _numpy_fallback(volume_hu: np.ndarray, masks: Dict[str, np.ndarray]) -> np.ndarray:
    """Pure numpy/scipy radiomics — last resort fallback."""
    all_feats: List[np.ndarray] = []
    # Use first available mask, or whole volume
    mask = next(iter(masks.values())) if masks else np.ones_like(volume_hu, dtype=np.uint8)
    voxels = volume_hu[mask > 0].astype(np.float32)
    if len(voxels) < 10:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # Subsample to 64³ for speed
    vol_s, msk_s = _subsample(volume_hu, mask, 64)
    q = _quantise(vol_s)

    raw = np.concatenate([
        _first_order(voxels[:50000]),   # cap voxels for speed
        _shape_features(msk_s),
        _glcm_features(q),
        _glrlm_features(q),
    ])
    raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
    return _pad_or_tile(raw, FEATURE_DIM)


# ══════════════════════════════════════════════════════════════════════════════
# Shared utilities
# ══════════════════════════════════════════════════════════════════════════════

def _subsample(volume: np.ndarray, mask: np.ndarray, max_dim: int):
    D, H, W = volume.shape
    if D <= max_dim and H <= max_dim and W <= max_dim:
        return volume, mask
    f = (max(1, D // max_dim), max(1, H // max_dim), max(1, W // max_dim))
    return volume[::f[0], ::f[1], ::f[2]], mask[::f[0], ::f[1], ::f[2]]


def _pad_or_tile(features: np.ndarray, target: int) -> np.ndarray:
    n = len(features)
    if n == target:
        return features.astype(np.float32)
    if n > target:
        return features[:target].astype(np.float32)
    return np.tile(features, (target // n) + 1)[:target].astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Public API
# ══════════════════════════════════════════════════════════════════════════════

def unavailable_named_records(
    series_id: str,
    quality_status: str,
    config_hash: str,
) -> List[RadiomicsRecord]:
    return [
        RadiomicsRecord(
            series_id=series_id,
            anatomy_id=f"totalsegmentator:{anatomy}",
            feature_id="__availability__",
            value=None,
            availability="unavailable",
            quality_status=quality_status,
            extraction_config_hash=config_hash,
        )
        for anatomy in CHEST_ORGANS
    ]


class RadiomicsExtractor:
    """
    Multi-level radiomics extractor.

    Automatically selects the best available backend:
      Level 1: TotalSegmentator (per-organ masks) + pyradiomics  [best quality]
      Level 2: HU-threshold masks + pyradiomics                  [good quality]
      Level 3: Pure numpy/scipy                                   [always works]

    ``extract`` is legacy-only and produces a fixed FEATURE_DIM vector.
    ``extract_named`` is the strict semantic API used by case packages.
    The same instance is reused across cases — pyradiomics extractor
    is built once and cached.
    """

    def __init__(self, feature_classes=None, settings=None, fast_totalseg: bool = True):
        """
        Args:
            feature_classes: Ignored (kept for API compatibility)
            settings:        Ignored (kept for API compatibility)
            fast_totalseg:   Use TotalSegmentator fast mode (3mm, ~30s/case on T4)
                             vs full mode (1.5mm, ~3min/case). Fast recommended for Colab.
        """
        self.fast_totalseg = fast_totalseg
        self._pyrad = None

        if HAS_PYRADIOMICS:
            try:
                self._pyrad = _build_pyrad_extractor()
                logger.info("RadiomicsExtractor: pyradiomics available")
            except Exception as e:
                logger.warning(f"pyradiomics extractor init failed: {e}")

        if HAS_TOTALSEG and self._pyrad:
            self._level = 1
            logger.info("RadiomicsExtractor: Level 1 — TotalSegmentator + pyradiomics")
        elif self._pyrad:
            self._level = 2
            logger.info("RadiomicsExtractor: Level 2 — HU-threshold masks + pyradiomics")
        else:
            self._level = 3
            logger.warning(
                "RadiomicsExtractor: Level 3 — pure numpy/scipy fallback "
                "(install pyradiomics for full quality)"
            )

    @property
    def level(self) -> int:
        """Active backend level (1=best, 3=fallback)."""
        return self._level

    @property
    def named_config_hash(self) -> str:
        return named_extraction_config_hash(fast_totalseg=self.fast_totalseg)

    def extract_named(
        self,
        series_id: str,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        representative_acquisition: bool,
        geometry_valid: bool = True,
    ) -> List[RadiomicsRecord]:
        """Extract serious named radiomics without semantic fallback substitution."""
        config_hash = named_extraction_config_hash(
            spacing=spacing,
            fast_totalseg=self.fast_totalseg,
        )
        if not representative_acquisition:
            return unavailable_named_records(
                series_id, "not_applicable", config_hash
            )
        if not geometry_valid:
            return unavailable_named_records(
                series_id, "invalid_geometry", config_hash
            )
        if not HAS_TOTALSEG:
            return unavailable_named_records(
                series_id, "mask_unavailable", config_hash
            )
        if self._pyrad is None or not HAS_SITK:
            return unavailable_named_records(
                series_id, "extraction_failed", config_hash
            )

        volume_crop, _ = _crop_to_chest(volume, spacing, target_mm=300.0)
        masks = segment_with_totalsegmentator(
            volume_crop, spacing, fast=self.fast_totalseg
        )
        if not masks:
            return unavailable_named_records(
                series_id, "mask_unavailable", config_hash
            )

        records = []
        for anatomy in CHEST_ORGANS:
            anatomy_id = f"totalsegmentator:{anatomy}"
            mask = masks.get(anatomy)
            if mask is None:
                records.append(RadiomicsRecord(
                    series_id=series_id,
                    anatomy_id=anatomy_id,
                    feature_id="__availability__",
                    value=None,
                    availability="unavailable",
                    quality_status="mask_unavailable",
                    extraction_config_hash=config_hash,
                ))
            elif int(mask.sum()) < 100:
                records.append(RadiomicsRecord(
                    series_id=series_id,
                    anatomy_id=anatomy_id,
                    feature_id="__availability__",
                    value=None,
                    availability="unavailable",
                    quality_status="insufficient_voxels",
                    extraction_config_hash=config_hash,
                ))
            else:
                records.extend(_pyrad_extract_organ_named(
                    self._pyrad,
                    series_id,
                    anatomy_id,
                    volume_crop,
                    mask,
                    spacing,
                    config_hash,
                ))
        return records

    def extract(
        self,
        volume: np.ndarray,
        mask: Optional[np.ndarray] = None,
        spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
        label: int = 1,
    ) -> np.ndarray:
        """
        Extract radiomics features from a CT volume.

        Args:
            volume:  (D, H, W) HU array
            mask:    Ignored at Level 1 (TotalSegmentator generates its own masks).
                     Used as the single region at Level 2/3 if provided.
            spacing: Voxel spacing (z, y, x) in mm — important for shape features
            label:   Ignored (kept for API compatibility)

        Returns:
            (FEATURE_DIM,) = (1500,) float32 feature vector
        """
        try:
            if self._level == 1:
                return self._extract_level1(volume, spacing)
            elif self._level == 2:
                return self._extract_level2(volume, mask, spacing)
            else:
                masks = _threshold_masks(volume) if mask is None else {"region": mask}
                return _numpy_fallback(volume, masks)
        except Exception as e:
            logger.warning(f"Radiomics extraction failed at level {self._level}: {e}")
            return np.zeros(FEATURE_DIM, dtype=np.float32)

    def _extract_level1(
        self,
        volume_hu: np.ndarray,
        spacing: Tuple[float, float, float],
    ) -> np.ndarray:
        """TotalSegmentator segmentation + pyradiomics per organ."""
        # Crop to chest before segmentation — reduces memory on long volumes
        vol_crop, _ = _crop_to_chest(volume_hu, spacing, target_mm=300.0)
        masks = segment_with_totalsegmentator(vol_crop, spacing, fast=self.fast_totalseg)

        if not masks:
            logger.warning("TotalSegmentator returned no masks — falling back to Level 2")
            return self._extract_level2(volume_hu, None, spacing)

        return _extract_with_pyradiomics(vol_crop, masks, spacing)

    def _extract_level2(
        self,
        volume_hu: np.ndarray,
        mask: Optional[np.ndarray],
        spacing: Tuple[float, float, float],
    ) -> np.ndarray:
        """HU-threshold masks + pyradiomics."""
        if mask is not None and mask.sum() > 100:
            masks = {"region": mask}
        else:
            masks = _threshold_masks(volume_hu)

        if not masks:
            logger.warning("No valid masks for Level 2 — falling back to Level 3")
            return _numpy_fallback(volume_hu, {})

        return _extract_with_pyradiomics(volume_hu, masks, spacing)

    def extract_multi_region(
        self,
        volume: np.ndarray,
        masks: Dict[str, np.ndarray],
        spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
    ) -> np.ndarray:
        """
        Extract pyradiomics features for explicitly provided organ masks.
        Useful when masks are pre-computed externally.
        """
        if self._pyrad and HAS_SITK:
            return _extract_with_pyradiomics(volume, masks, spacing)
        return _numpy_fallback(volume, masks)

    def get_feature_names(self) -> List[str]:
        return [f"feature_{i}" for i in range(FEATURE_DIM)]


def extract_radiomics_features(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
    feature_dim: int = FEATURE_DIM,
) -> np.ndarray:
    """Convenience wrapper — creates a RadiomicsExtractor and extracts once."""
    extractor = RadiomicsExtractor()
    features = extractor.extract(volume, mask, spacing)
    return _pad_or_tile(features, feature_dim)
