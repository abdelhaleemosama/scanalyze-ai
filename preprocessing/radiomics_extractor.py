"""Radiomics feature extraction using PyRadiomics."""

import numpy as np
from typing import Dict, Optional, List, Tuple
import logging
from pathlib import Path

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

try:
    from radiomics import featureextractor
    HAS_RADIOMICS = True
except ImportError:
    HAS_RADIOMICS = False

logger = logging.getLogger(__name__)


class RadiomicsExtractor:
    """
    Extract radiomics features using PyRadiomics.
    Requires segmentation masks for organ-specific features.
    """
    
    # Feature categories
    FEATURE_CLASSES = [
        'firstorder',
        'shape',
        'glcm',
        'gldm',
        'glrlm',
        'glszm',
        'ngtdm',
    ]
    
    def __init__(
        self,
        feature_classes: Optional[List[str]] = None,
        settings: Optional[Dict] = None,
    ):
        """
        Initialize the radiomics extractor.
        
        Args:
            feature_classes: List of feature classes to extract
            settings: PyRadiomics settings dictionary
        """
        if not HAS_RADIOMICS:
            logger.warning("PyRadiomics not installed. Radiomics features will be zeros.")
            self.extractor = None
            return
        
        if not HAS_SITK:
            logger.warning("SimpleITK not installed. Required for radiomics.")
            self.extractor = None
            return
        
        # Default settings
        default_settings = {
            'binWidth': 25,
            'resampledPixelSpacing': None,  # We resample beforehand
            'interpolator': 'sitkBSpline',
            'verbose': False,
        }
        
        if settings:
            default_settings.update(settings)
        
        # Initialize extractor
        self.extractor = featureextractor.RadiomicsFeatureExtractor(**default_settings)
        
        # Disable all features first
        self.extractor.disableAllFeatures()
        
        # Enable requested feature classes
        feature_classes = feature_classes or self.FEATURE_CLASSES
        for fc in feature_classes:
            self.extractor.enableFeatureClassByName(fc)
        
        logger.info(f"RadiomicsExtractor initialized with classes: {feature_classes}")
    
    def extract(
        self,
        volume: np.ndarray,
        mask: Optional[np.ndarray] = None,
        label: int = 1,
    ) -> np.ndarray:
        """
        Extract radiomics features from a volume.
        
        Args:
            volume: 3D numpy array (D, H, W)
            mask: Binary segmentation mask (same shape). If None, uses whole volume.
            label: Label value in mask to use
            
        Returns:
            Feature vector as numpy array
        """
        if self.extractor is None:
            # Return zeros if radiomics not available
            return np.zeros(1500, dtype=np.float32)
        
        # Create mask if not provided
        if mask is None:
            mask = np.ones_like(volume, dtype=np.uint8)
        
        # Convert to SimpleITK
        image_sitk = sitk.GetImageFromArray(volume.astype(np.float32))
        mask_sitk = sitk.GetImageFromArray(mask.astype(np.uint8))
        
        try:
            # Extract features
            result = self.extractor.execute(image_sitk, mask_sitk, label=label)
            
            # Filter out diagnostics and get only feature values
            features = []
            for key, value in result.items():
                if not key.startswith('diagnostics_'):
                    try:
                        features.append(float(value))
                    except (TypeError, ValueError):
                        pass
            
            features = np.array(features, dtype=np.float32)
            logger.debug(f"Extracted {len(features)} radiomics features")
            return features
            
        except Exception as e:
            logger.warning(f"Radiomics extraction failed: {e}")
            return np.zeros(1500, dtype=np.float32)
    
    def extract_multi_region(
        self,
        volume: np.ndarray,
        masks: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """
        Extract radiomics features from multiple regions.
        
        Args:
            volume: 3D numpy array
            masks: Dictionary mapping region names to masks
            
        Returns:
            Concatenated feature vector
        """
        all_features = []
        
        for region_name, mask in masks.items():
            logger.debug(f"Extracting features for region: {region_name}")
            features = self.extract(volume, mask)
            all_features.append(features)
        
        return np.concatenate(all_features)
    
    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        if self.extractor is None:
            return []
        
        # Extract from dummy to get names
        dummy_image = sitk.GetImageFromArray(np.zeros((10, 10, 10), dtype=np.float32))
        dummy_mask = sitk.GetImageFromArray(np.ones((10, 10, 10), dtype=np.uint8))
        
        try:
            result = self.extractor.execute(dummy_image, dummy_mask)
            return [k for k in result.keys() if not k.startswith('diagnostics_')]
        except:
            return []


def create_lung_mask(volume: np.ndarray, hu_threshold: float = -400) -> np.ndarray:
    """
    Create a simple lung mask based on HU thresholding.
    For production, use TotalSegmentator.
    
    Args:
        volume: Volume in HU
        hu_threshold: Threshold for lung tissue
        
    Returns:
        Binary lung mask
    """
    # Simple thresholding
    mask = volume < hu_threshold
    
    # Remove small objects (basic morphology)
    try:
        from scipy import ndimage
        # Fill holes
        mask = ndimage.binary_fill_holes(mask)
        # Remove small objects
        mask = ndimage.binary_opening(mask, iterations=2)
        mask = ndimage.binary_closing(mask, iterations=2)
    except ImportError:
        pass
    
    return mask.astype(np.uint8)


def extract_radiomics_features(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    feature_dim: int = 1500,
) -> np.ndarray:
    """
    Convenience function to extract radiomics features.
    
    Args:
        volume: 3D volume (can be windowed or HU)
        mask: Optional segmentation mask
        feature_dim: Expected feature dimension (pads/truncates)
        
    Returns:
        Feature vector of shape (feature_dim,)
    """
    extractor = RadiomicsExtractor()
    features = extractor.extract(volume, mask)
    
    # Ensure consistent dimension
    if len(features) < feature_dim:
        features = np.pad(features, (0, feature_dim - len(features)))
    elif len(features) > feature_dim:
        features = features[:feature_dim]
    
    return features
