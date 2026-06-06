"""Volume processing utilities (resampling, resizing, etc.)."""

import numpy as np
from typing import Any, Dict, Tuple, Optional, List
import logging

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

logger = logging.getLogger(__name__)


class VolumeProcessor:
    """
    Process 3D volumes: resampling, resizing, padding, cropping.
    """
    
    def __init__(
        self,
        target_spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
        target_shape: Tuple[int, int, int] = (128, 256, 256),
    ):
        """
        Initialize the volume processor.
        
        Args:
            target_spacing: Target spacing (D, H, W) in mm
            target_shape: Target shape (D, H, W)
        """
        self.target_spacing = target_spacing
        self.target_shape = target_shape
    
    def process(
        self,
        volume: np.ndarray,
        original_spacing: Tuple[float, float, float],
        resample: bool = True,
        resize: bool = True,
    ) -> np.ndarray:
        """
        Process a volume through the full pipeline.
        
        Args:
            volume: Input volume (D, H, W)
            original_spacing: Original spacing (W, H, D) or (D, H, W) depending on loader
            resample: Whether to resample to target spacing
            resize: Whether to resize to target shape
            
        Returns:
            Processed volume
        """
        # Resample to isotropic spacing
        if resample:
            # Convert spacing to (D, H, W) if needed
            if len(original_spacing) == 3:
                spacing = (original_spacing[2], original_spacing[1], original_spacing[0])
            else:
                spacing = original_spacing
            volume = self.resample_volume(volume, spacing, self.target_spacing)
        
        # Resize to target shape
        if resize:
            volume = self.resize_volume(volume, self.target_shape)
        
        return volume

    def normalize_full_volume(
        self,
        volume: np.ndarray,
        original_spacing: Tuple[float, float, float],
    ) -> np.ndarray:
        """Resample a complete series without cropping or fixed-shape resizing."""
        spacing_dhw = (
            (original_spacing[2], original_spacing[1], original_spacing[0])
            if len(original_spacing) == 3
            else original_spacing
        )
        return self.resample_volume(volume, spacing_dhw, self.target_spacing)

    def get_normalized_transform_metadata(
        self,
        original_shape: Tuple[int, int, int],
        original_spacing: Tuple[float, float, float],
        original_geometry: Optional[Dict[str, Any]] = None,
    ) -> dict:
        """Describe raw-to-normalized geometry with no center crop."""
        metadata = self.get_transform_metadata(
            original_shape=original_shape,
            original_spacing=original_spacing,
            original_geometry=original_geometry,
            resample=True,
            resize=False,
        )
        metadata["lineage"] = "full_coverage_physical_patch_v1"
        metadata["resize_mode"] = "none"
        metadata["center_crop_or_pad_dhw"] = []
        metadata["normalized_dhw_to_patient_affine"] = metadata.get(
            "model_dhw_to_patient_affine"
        )
        metadata.pop("model_dhw_to_patient_affine", None)
        metadata.pop("preprocessed_dhw_to_patient_affine", None)
        return metadata

    def get_transform_metadata(
        self,
        original_shape: Tuple[int, int, int],
        original_spacing: Tuple[float, float, float],
        original_geometry: Optional[Dict[str, Any]] = None,
        resample: bool = True,
        resize: bool = True,
    ) -> dict:
        """Describe the deterministic resample and center crop/pad transform."""
        spacing_dhw = (
            (original_spacing[2], original_spacing[1], original_spacing[0])
            if len(original_spacing) == 3
            else original_spacing
        )
        zoom_factors = [
            float(source_spacing) / float(target_spacing)
            for source_spacing, target_spacing in zip(spacing_dhw, self.target_spacing)
        ]
        resampled_shape = [
            int(round(float(size) * float(zoom)))
            for size, zoom in zip(original_shape, zoom_factors)
        ]
        working_shape = list(resampled_shape if resample else original_shape)
        output_shape = list(self.target_shape if resize else working_shape)

        metadata = {
            "original_shape_dhw": [int(value) for value in original_shape],
            "original_spacing_input": [float(value) for value in original_spacing],
            "target_spacing_dhw": [float(value) for value in self.target_spacing],
            "target_shape_dhw": [int(value) for value in output_shape],
            "resample_enabled": bool(resample),
            "resize_enabled": bool(resize),
            "resize_mode": "center_pad_or_crop" if resize else "none",
        }

        metadata["spacing_dhw_used_for_resample"] = [float(value) for value in spacing_dhw]
        metadata["resample_zoom_factors_dhw"] = zoom_factors
        metadata["estimated_resampled_shape_dhw"] = resampled_shape

        crop_or_pad = []
        for dim_index, (source_size, target_size) in enumerate(zip(working_shape, output_shape)):
            if source_size > target_size:
                crop_start = int((source_size - target_size) // 2)
                crop_end = int(crop_start + target_size)
                pad_before = 0
                pad_after = 0
                output_source_size = int(target_size)
            else:
                crop_start = 0
                crop_end = int(source_size)
                pad_before = int((target_size - source_size) // 2)
                pad_after = int(target_size - source_size - pad_before)
                output_source_size = int(source_size)

            crop_or_pad.append(
                {
                    "dim": dim_index,
                    "source_size": int(source_size),
                    "target_size": int(target_size),
                    "crop_start": crop_start,
                    "crop_end": crop_end,
                    "pad_before": pad_before,
                    "pad_after": pad_after,
                    "output_source_size": output_source_size,
                }
            )

        metadata["center_crop_or_pad_dhw"] = crop_or_pad
        affine = self._build_model_dhw_to_patient_affine(
            original_geometry=original_geometry or {},
            zoom_factors=zoom_factors if resample else [1.0, 1.0, 1.0],
            crop_or_pad=crop_or_pad,
        )
        if affine is not None:
            metadata["model_dhw_to_patient_affine"] = affine.tolist()
            metadata["preprocessed_dhw_to_patient_affine"] = affine.tolist()
            metadata["affine_input_order"] = "dhw"
            if original_geometry and original_geometry.get("frame_of_reference_uid"):
                metadata["frame_of_reference_uid"] = str(original_geometry["frame_of_reference_uid"])
            if original_geometry and original_geometry.get("series_instance_uid"):
                metadata["source_series_instance_uid"] = str(original_geometry["series_instance_uid"])
        return metadata

    def _build_model_dhw_to_patient_affine(
        self,
        original_geometry: Dict[str, Any],
        zoom_factors: List[float],
        crop_or_pad: List[Dict[str, int]],
    ) -> Optional[np.ndarray]:
        """Compose preprocessing index transforms with DICOM patient geometry."""
        try:
            image_position = np.asarray(original_geometry["image_position_patient"], dtype=np.float64)
            image_orientation = np.asarray(original_geometry["image_orientation_patient"], dtype=np.float64)
            pixel_spacing = original_geometry.get("spacing", original_geometry.get("pixel_spacing"))
            if pixel_spacing is None or len(pixel_spacing) < 3:
                return None

            row_direction = image_orientation[:3]
            column_direction = image_orientation[3:6]
            row_spacing = float(pixel_spacing[0])
            column_spacing = float(pixel_spacing[1])
            slice_vector = self._slice_step_vector(
                original_geometry=original_geometry,
                row_direction=row_direction,
                column_direction=column_direction,
                fallback_slice_spacing=float(pixel_spacing[2]),
            )

            patient_vectors = [
                slice_vector,
                column_direction * row_spacing,
                row_direction * column_spacing,
            ]

            affine = np.eye(4, dtype=np.float64)
            translation = image_position.astype(np.float64)
            for dim_index, transform in enumerate(crop_or_pad):
                zoom = float(zoom_factors[dim_index]) if dim_index < len(zoom_factors) else 1.0
                if abs(zoom) <= 1e-8:
                    return None
                offset = (float(transform["crop_start"]) - float(transform["pad_before"])) / zoom
                affine[:3, dim_index] = patient_vectors[dim_index] / zoom
                translation = translation + patient_vectors[dim_index] * offset

            affine[:3, 3] = translation
            return affine
        except Exception:
            return None

    def _slice_step_vector(
        self,
        original_geometry: Dict[str, Any],
        row_direction: np.ndarray,
        column_direction: np.ndarray,
        fallback_slice_spacing: float,
    ) -> np.ndarray:
        positions = original_geometry.get("slice_positions_patient") or []
        if len(positions) >= 2:
            first = np.asarray(positions[0], dtype=np.float64)
            second = np.asarray(positions[1], dtype=np.float64)
            delta = second - first
            if float(np.linalg.norm(delta)) > 1e-8:
                return delta

        normal = np.cross(row_direction, column_direction)
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm <= 1e-8:
            return np.asarray([0.0, 0.0, float(fallback_slice_spacing)], dtype=np.float64)
        return normal / normal_norm * float(fallback_slice_spacing)
    
    def resample_volume(
        self,
        volume: np.ndarray,
        original_spacing: Tuple[float, float, float],
        target_spacing: Tuple[float, float, float],
        order: int = 1,
    ) -> np.ndarray:
        """
        Resample volume to target spacing.
        
        Args:
            volume: Input volume (D, H, W)
            original_spacing: Original spacing (D, H, W)
            target_spacing: Target spacing (D, H, W)
            order: Interpolation order (0=nearest, 1=linear, 3=cubic)
            
        Returns:
            Resampled volume
        """
        if not HAS_SCIPY:
            logger.warning("scipy not available, skipping resampling")
            return volume
        
        # Calculate zoom factors
        zoom_factors = [o / t for o, t in zip(original_spacing, target_spacing)]
        
        # Resample
        resampled = ndimage.zoom(volume, zoom_factors, order=order)
        
        logger.debug(f"Resampled from {volume.shape} to {resampled.shape}")
        return resampled.astype(np.float32)
    
    def resize_volume(
        self,
        volume: np.ndarray,
        target_shape: Tuple[int, int, int],
        mode: str = "pad_or_crop",
    ) -> np.ndarray:
        """
        Resize volume to target shape.
        
        Args:
            volume: Input volume (D, H, W)
            target_shape: Target shape (D, H, W)
            mode: 'pad_or_crop', 'zoom', or 'center_crop'
            
        Returns:
            Resized volume
        """
        if mode == "pad_or_crop":
            return self._pad_or_crop(volume, target_shape)
        elif mode == "zoom":
            return self._zoom_to_shape(volume, target_shape)
        elif mode == "center_crop":
            return self._center_crop(volume, target_shape)
        else:
            raise ValueError(f"Unknown resize mode: {mode}")
    
    def _pad_or_crop(
        self,
        volume: np.ndarray,
        target_shape: Tuple[int, int, int],
    ) -> np.ndarray:
        """Pad or crop volume to target shape, centered."""
        result = np.zeros(target_shape, dtype=volume.dtype)
        
        # Calculate padding/cropping for each dimension
        for dim in range(3):
            src_size = volume.shape[dim]
            tgt_size = target_shape[dim]
            
            if src_size > tgt_size:
                # Need to crop
                start = (src_size - tgt_size) // 2
                if dim == 0:
                    volume = volume[start:start + tgt_size, :, :]
                elif dim == 1:
                    volume = volume[:, start:start + tgt_size, :]
                else:
                    volume = volume[:, :, start:start + tgt_size]
        
        # Now pad if needed
        pad_d = (target_shape[0] - volume.shape[0]) // 2
        pad_h = (target_shape[1] - volume.shape[1]) // 2
        pad_w = (target_shape[2] - volume.shape[2]) // 2
        
        # Handle odd differences
        pad_d2 = target_shape[0] - volume.shape[0] - pad_d
        pad_h2 = target_shape[1] - volume.shape[1] - pad_h
        pad_w2 = target_shape[2] - volume.shape[2] - pad_w
        
        result[
            pad_d:pad_d + volume.shape[0],
            pad_h:pad_h + volume.shape[1],
            pad_w:pad_w + volume.shape[2]
        ] = volume
        
        return result
    
    def _zoom_to_shape(
        self,
        volume: np.ndarray,
        target_shape: Tuple[int, int, int],
    ) -> np.ndarray:
        """Zoom volume to exactly match target shape."""
        if not HAS_SCIPY:
            return self._pad_or_crop(volume, target_shape)
        
        zoom_factors = [t / s for t, s in zip(target_shape, volume.shape)]
        return ndimage.zoom(volume, zoom_factors, order=1).astype(np.float32)
    
    def _center_crop(
        self,
        volume: np.ndarray,
        target_shape: Tuple[int, int, int],
    ) -> np.ndarray:
        """Center crop volume (no padding)."""
        d, h, w = volume.shape
        td, th, tw = target_shape
        
        # Start positions
        sd = max(0, (d - td) // 2)
        sh = max(0, (h - th) // 2)
        sw = max(0, (w - tw) // 2)
        
        # Extract
        cropped = volume[sd:sd + td, sh:sh + th, sw:sw + tw]
        
        # Pad if source is smaller
        if cropped.shape != target_shape:
            cropped = self._pad_or_crop(cropped, target_shape)
        
        return cropped


def normalize_volume(
    volume: np.ndarray,
    method: str = "minmax",
    clip_percentile: Optional[Tuple[float, float]] = None,
) -> np.ndarray:
    """
    Normalize a volume.
    
    Args:
        volume: Input volume
        method: 'minmax', 'zscore', or 'unit'
        clip_percentile: Optional (low, high) percentiles to clip
        
    Returns:
        Normalized volume
    """
    volume = volume.astype(np.float32)
    
    # Clip outliers
    if clip_percentile:
        low = np.percentile(volume, clip_percentile[0])
        high = np.percentile(volume, clip_percentile[1])
        volume = np.clip(volume, low, high)
    
    if method == "minmax":
        v_min, v_max = volume.min(), volume.max()
        if v_max - v_min > 0:
            volume = (volume - v_min) / (v_max - v_min)
    elif method == "zscore":
        mean, std = volume.mean(), volume.std()
        if std > 0:
            volume = (volume - mean) / std
    elif method == "unit":
        norm = np.linalg.norm(volume)
        if norm > 0:
            volume = volume / norm
    
    return volume
