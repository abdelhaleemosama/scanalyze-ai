"""3D Data augmentation for CT volumes."""

import numpy as np
from typing import Tuple, Optional, Callable
import logging

try:
    from scipy import ndimage
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

logger = logging.getLogger(__name__)


class Augmentation3D:
    """
    3D augmentation pipeline for CT volumes.
    """
    
    def __init__(
        self,
        rotation_range: float = 15.0,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        flip_prob: float = 0.5,
        intensity_shift_range: float = 0.1,
        intensity_scale_range: Tuple[float, float] = (0.9, 1.1),
        noise_std: float = 0.02,
        elastic_alpha: float = 0.0,
        elastic_sigma: float = 0.0,
        apply_prob: float = 0.5,
    ):
        """
        Initialize augmentation.
        
        Args:
            rotation_range: Maximum rotation angle in degrees
            scale_range: (min, max) scaling factors
            flip_prob: Probability of flipping
            intensity_shift_range: Max intensity shift
            intensity_scale_range: (min, max) intensity scaling
            noise_std: Gaussian noise standard deviation
            elastic_alpha: Elastic deformation strength (0 to disable)
            elastic_sigma: Elastic deformation smoothness
            apply_prob: Overall probability of applying augmentation
        """
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        self.flip_prob = flip_prob
        self.intensity_shift_range = intensity_shift_range
        self.intensity_scale_range = intensity_scale_range
        self.noise_std = noise_std
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.apply_prob = apply_prob
    
    def __call__(
        self,
        lung_window: np.ndarray,
        mediastinum_window: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply augmentations to both windows.
        
        Args:
            lung_window: (D, H, W) lung-windowed volume
            mediastinum_window: (D, H, W) mediastinum-windowed volume
            
        Returns:
            Augmented (lung_window, mediastinum_window)
        """
        if np.random.random() > self.apply_prob:
            return lung_window, mediastinum_window
        
        # Generate same random parameters for both volumes
        params = self._generate_params(lung_window.shape)
        
        # Apply geometric transforms
        lung_window = self._apply_geometric(lung_window, params)
        mediastinum_window = self._apply_geometric(mediastinum_window, params)
        
        # Apply intensity transforms (potentially different)
        lung_window = self._apply_intensity(lung_window)
        mediastinum_window = self._apply_intensity(mediastinum_window)
        
        return lung_window.astype(np.float32), mediastinum_window.astype(np.float32)

    def apply_patch_collection(
        self,
        lung_patches: np.ndarray,
        mediastinum_patches: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply fast geometry-preserving augmentation to case-package patches.

        Independently rotating/scaling every full-coverage patch is expensive
        and breaks the physical relationship between patches. Use vectorized
        intensity augmentation for this input lineage instead.
        """
        if np.random.random() > self.apply_prob:
            return (
                lung_patches.astype(np.float32, copy=False),
                mediastinum_patches.astype(np.float32, copy=False),
            )

        lung = np.asarray(lung_patches, dtype=np.float32)
        mediastinum = np.asarray(mediastinum_patches, dtype=np.float32)
        lung = (
            lung * np.random.uniform(*self.intensity_scale_range)
            + np.random.uniform(-self.intensity_shift_range, self.intensity_shift_range)
        )
        mediastinum = (
            mediastinum * np.random.uniform(*self.intensity_scale_range)
            + np.random.uniform(-self.intensity_shift_range, self.intensity_shift_range)
        )
        if self.noise_std > 0:
            lung = lung + np.random.normal(0, self.noise_std, lung.shape).astype(np.float32)
            mediastinum = mediastinum + np.random.normal(
                0, self.noise_std, mediastinum.shape
            ).astype(np.float32)
        return (
            np.clip(lung, 0, 1).astype(np.float32, copy=False),
            np.clip(mediastinum, 0, 1).astype(np.float32, copy=False),
        )
    
    def _generate_params(self, shape: Tuple[int, int, int]) -> dict:
        """Generate random transformation parameters."""
        params = {}
        
        # Rotation angles for each axis
        params['rotation'] = [
            np.random.uniform(-self.rotation_range, self.rotation_range),
            np.random.uniform(-self.rotation_range, self.rotation_range),
            np.random.uniform(-self.rotation_range, self.rotation_range),
        ]
        
        # Scale factor
        params['scale'] = np.random.uniform(*self.scale_range)
        
        # Flip flags
        params['flip_d'] = np.random.random() < self.flip_prob
        params['flip_h'] = np.random.random() < self.flip_prob
        params['flip_w'] = np.random.random() < self.flip_prob
        
        return params
    
    def _apply_geometric(self, volume: np.ndarray, params: dict) -> np.ndarray:
        """Apply geometric transformations."""
        if not HAS_SCIPY:
            # Only apply flips if scipy not available
            if params['flip_d']:
                volume = np.flip(volume, axis=0)
            if params['flip_h']:
                volume = np.flip(volume, axis=1)
            if params['flip_w']:
                volume = np.flip(volume, axis=2)
            return np.ascontiguousarray(volume)
        
        # Store original shape for resize after scaling
        original_shape = volume.shape
        
        # Rotation
        if any(abs(r) > 0.1 for r in params['rotation']):
            # Rotate around z-axis (axial plane)
            volume = ndimage.rotate(
                volume, params['rotation'][2],
                axes=(1, 2), reshape=False, order=1, mode='constant', cval=0
            )
            # Rotate around y-axis (coronal plane)
            volume = ndimage.rotate(
                volume, params['rotation'][1],
                axes=(0, 2), reshape=False, order=1, mode='constant', cval=0
            )
            # Rotate around x-axis (sagittal plane) - usually smaller
            volume = ndimage.rotate(
                volume, params['rotation'][0] * 0.5,  # Reduce sagittal rotation
                axes=(0, 1), reshape=False, order=1, mode='constant', cval=0
            )
        
        # Scale
        if abs(params['scale'] - 1.0) > 0.01:
            volume = ndimage.zoom(volume, params['scale'], order=1)
            # Crop or pad to original size
            volume = self._resize_to_original(volume, original_shape)
        
        # Flips
        if params['flip_d']:
            volume = np.flip(volume, axis=0)
        if params['flip_h']:
            volume = np.flip(volume, axis=1)
        if params['flip_w']:
            volume = np.flip(volume, axis=2)
        
        return np.ascontiguousarray(volume)
    
    def _apply_intensity(self, volume: np.ndarray) -> np.ndarray:
        """Apply intensity transformations."""
        # Intensity shift
        if self.intensity_shift_range > 0:
            shift = np.random.uniform(-self.intensity_shift_range, self.intensity_shift_range)
            volume = volume + shift
        
        # Intensity scale
        if self.intensity_scale_range != (1.0, 1.0):
            scale = np.random.uniform(*self.intensity_scale_range)
            volume = volume * scale
        
        # Gaussian noise
        if self.noise_std > 0:
            noise = np.random.normal(0, self.noise_std, volume.shape)
            volume = volume + noise
        
        # Clip to valid range
        volume = np.clip(volume, 0, 1)
        
        return volume
    
    def _resize_to_original(self, volume: np.ndarray, original_shape: Tuple[int, int, int]) -> np.ndarray:
        """Resize volume back to original shape after scaling."""
        current_shape = volume.shape
        
        # If shapes match, return as-is
        if current_shape == original_shape:
            return volume
        
        # Crop if larger
        slices = []
        for dim in range(3):
            if current_shape[dim] > original_shape[dim]:
                start = (current_shape[dim] - original_shape[dim]) // 2
                end = start + original_shape[dim]
                slices.append(slice(start, end))
            else:
                slices.append(slice(None))
        
        volume = volume[slices[0], slices[1], slices[2]]
        
        # Pad if smaller
        current_shape = volume.shape
        if current_shape != original_shape:
            pad_widths = []
            for dim in range(3):
                diff = original_shape[dim] - current_shape[dim]
                pad_before = diff // 2
                pad_after = diff - pad_before
                pad_widths.append((pad_before, pad_after))
            
            volume = np.pad(volume, pad_widths, mode='constant', constant_values=0)
        
        return volume


class NoAugmentation:
    """No-op augmentation for validation/testing."""
    
    def __call__(
        self,
        lung_window: np.ndarray,
        mediastinum_window: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return lung_window.astype(np.float32), mediastinum_window.astype(np.float32)

    def apply_patch_collection(
        self,
        lung_patches: np.ndarray,
        mediastinum_patches: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        return (
            lung_patches.astype(np.float32, copy=False),
            mediastinum_patches.astype(np.float32, copy=False),
        )


def get_train_transforms(config) -> Augmentation3D:
    """Get training augmentation based on config."""
    tier = getattr(config, '_current_tier', 1)
    
    if tier == 1:
        return Augmentation3D(
            rotation_range=config.tier1.rotation_range,
            scale_range=tuple(config.tier1.scale_range),
            flip_prob=0.5,
            intensity_shift_range=config.tier1.intensity_shift_range,
            apply_prob=config.tier1.augment_prob,
        )
    else:
        # Heavier augmentation for Tier 2 (less data)
        return Augmentation3D(
            rotation_range=config.tier2.rotation_range,
            scale_range=tuple(config.tier2.scale_range),
            flip_prob=0.5,
            intensity_shift_range=config.tier2.intensity_shift_range,
            noise_std=0.03,  # Add more noise
            apply_prob=config.tier2.augment_prob,
        )


def get_val_transforms(config) -> NoAugmentation:
    """Get validation/test transforms (no augmentation)."""
    return NoAugmentation()
