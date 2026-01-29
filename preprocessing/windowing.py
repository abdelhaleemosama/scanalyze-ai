"""CT windowing utilities."""

import numpy as np
from typing import Tuple


def apply_window(
    volume: np.ndarray,
    window_center: float,
    window_width: float,
    normalize: bool = True,
) -> np.ndarray:
    """
    Apply CT windowing to a volume.
    
    Args:
        volume: 3D numpy array in Hounsfield Units
        window_center: Center of the window (HU)
        window_width: Width of the window (HU)
        normalize: If True, normalize to [0, 1] range
        
    Returns:
        Windowed volume
    """
    # Calculate window bounds
    lower = window_center - window_width / 2
    upper = window_center + window_width / 2
    
    # Apply window
    windowed = np.clip(volume, lower, upper)
    
    # Normalize to [0, 1]
    if normalize:
        windowed = (windowed - lower) / (upper - lower)
    
    return windowed.astype(np.float32)


def apply_lung_window(
    volume: np.ndarray,
    center: float = -600.0,
    width: float = 1500.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Apply lung window settings.
    
    Default settings optimized for:
    - Lung parenchyma
    - Airways
    - Emphysema
    - Nodules
    
    Args:
        volume: 3D numpy array in HU
        center: Window center (default: -600)
        width: Window width (default: 1500)
        normalize: Normalize to [0, 1]
        
    Returns:
        Lung-windowed volume
    """
    return apply_window(volume, center, width, normalize)


def apply_mediastinum_window(
    volume: np.ndarray,
    center: float = 40.0,
    width: float = 400.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Apply mediastinum (soft tissue) window settings.
    
    Default settings optimized for:
    - Soft tissues
    - Lymph nodes
    - Vessels
    - Heart
    - Masses
    
    Args:
        volume: 3D numpy array in HU
        center: Window center (default: 40)
        width: Window width (default: 400)
        normalize: Normalize to [0, 1]
        
    Returns:
        Mediastinum-windowed volume
    """
    return apply_window(volume, center, width, normalize)


def apply_bone_window(
    volume: np.ndarray,
    center: float = 400.0,
    width: float = 1800.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Apply bone window settings.
    
    Args:
        volume: 3D numpy array in HU
        center: Window center (default: 400)
        width: Window width (default: 1800)
        normalize: Normalize to [0, 1]
        
    Returns:
        Bone-windowed volume
    """
    return apply_window(volume, center, width, normalize)


def apply_pe_window(
    volume: np.ndarray,
    center: float = 100.0,
    width: float = 700.0,
    normalize: bool = True,
) -> np.ndarray:
    """
    Apply pulmonary embolism (PE protocol) window settings.
    
    Args:
        volume: 3D numpy array in HU
        center: Window center (default: 100)
        width: Window width (default: 700)
        normalize: Normalize to [0, 1]
        
    Returns:
        PE-windowed volume
    """
    return apply_window(volume, center, width, normalize)


def get_window_settings(window_type: str) -> Tuple[float, float]:
    """
    Get standard window settings by name.
    
    Args:
        window_type: 'lung', 'mediastinum', 'bone', 'pe', 'liver', 'brain'
        
    Returns:
        (center, width) tuple
    """
    windows = {
        "lung": (-600.0, 1500.0),
        "mediastinum": (40.0, 400.0),
        "soft_tissue": (40.0, 400.0),
        "bone": (400.0, 1800.0),
        "pe": (100.0, 700.0),
        "liver": (30.0, 150.0),
        "brain": (40.0, 80.0),
        "stroke": (32.0, 8.0),
        "abdomen": (60.0, 400.0),
    }
    
    if window_type.lower() not in windows:
        raise ValueError(f"Unknown window type: {window_type}. Available: {list(windows.keys())}")
    
    return windows[window_type.lower()]
