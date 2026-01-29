"""Volume processing utilities (resampling, resizing, etc.)."""

import numpy as np
from typing import Tuple, Optional, List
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
