"""DICOM loading utilities."""

import logging
from pathlib import Path
from typing import Tuple, Optional, List, Union
import numpy as np

try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False

logger = logging.getLogger(__name__)


class DicomLoader:
    """
    Load DICOM series and convert to numpy arrays.
    Supports both pydicom and SimpleITK backends.
    """
    
    def __init__(self, backend: str = "auto"):
        """
        Initialize the DICOM loader.
        
        Args:
            backend: 'pydicom', 'sitk', or 'auto' (prefer SimpleITK)
        """
        if backend == "auto":
            self.backend = "sitk" if HAS_SITK else "pydicom"
        else:
            self.backend = backend
        
        if self.backend == "sitk" and not HAS_SITK:
            raise ImportError("SimpleITK is required for sitk backend")
        if self.backend == "pydicom" and not HAS_PYDICOM:
            raise ImportError("pydicom is required for pydicom backend")
        
        logger.info(f"DicomLoader using backend: {self.backend}")
    
    def load_series(
        self,
        dicom_dir: Union[str, Path],
    ) -> Tuple[np.ndarray, dict]:
        """
        Load a DICOM series from a directory.
        
        Args:
            dicom_dir: Path to directory containing DICOM files
            
        Returns:
            volume: 3D numpy array in HU (D, H, W)
            metadata: Dictionary with spacing, origin, direction, etc.
        """
        dicom_dir = Path(dicom_dir)
        
        if self.backend == "sitk":
            return self._load_sitk(dicom_dir)
        else:
            return self._load_pydicom(dicom_dir)
    
    def _load_sitk(self, dicom_dir: Path) -> Tuple[np.ndarray, dict]:
        """Load using SimpleITK."""
        # Get series IDs
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
        
        if not series_ids:
            raise ValueError(f"No DICOM series found in {dicom_dir}")
        
        # Use first series
        dicom_files = reader.GetGDCMSeriesFileNames(str(dicom_dir), series_ids[0])
        reader.SetFileNames(dicom_files)
        
        # Read image
        image = reader.Execute()
        
        # Convert to numpy (SimpleITK uses (D, H, W) order)
        volume = sitk.GetArrayFromImage(image)
        
        # Get metadata
        metadata = {
            "spacing": image.GetSpacing(),  # (W, H, D) in SimpleITK
            "origin": image.GetOrigin(),
            "direction": image.GetDirection(),
            "size": image.GetSize(),
            "num_slices": volume.shape[0],
        }
        
        logger.debug(f"Loaded volume shape: {volume.shape}, spacing: {metadata['spacing']}")
        return volume.astype(np.float32), metadata
    
    def _load_pydicom(self, dicom_dir: Path) -> Tuple[np.ndarray, dict]:
        """Load using pydicom."""
        # Find all DICOM files
        dicom_files = list(dicom_dir.glob("*.dcm"))
        if not dicom_files:
            # Try without extension
            dicom_files = [f for f in dicom_dir.iterdir() if f.is_file()]
        
        if not dicom_files:
            raise ValueError(f"No DICOM files found in {dicom_dir}")
        
        # Load all slices
        slices = []
        for dcm_path in dicom_files:
            try:
                ds = pydicom.dcmread(str(dcm_path))
                slices.append(ds)
            except Exception as e:
                logger.warning(f"Failed to read {dcm_path}: {e}")
        
        if not slices:
            raise ValueError(f"No valid DICOM files in {dicom_dir}")
        
        # Sort by slice location
        slices.sort(key=lambda x: float(x.ImagePositionPatient[2]) if hasattr(x, 'ImagePositionPatient') else float(x.InstanceNumber))
        
        # Convert to HU
        volume = self._slices_to_hu(slices)
        
        # Get spacing
        first_slice = slices[0]
        pixel_spacing = first_slice.PixelSpacing if hasattr(first_slice, 'PixelSpacing') else [1.0, 1.0]
        
        if len(slices) > 1:
            slice_thickness = abs(
                float(slices[1].ImagePositionPatient[2]) - float(slices[0].ImagePositionPatient[2])
            ) if hasattr(slices[0], 'ImagePositionPatient') else float(first_slice.SliceThickness)
        else:
            slice_thickness = float(first_slice.SliceThickness) if hasattr(first_slice, 'SliceThickness') else 1.0
        
        metadata = {
            "spacing": (float(pixel_spacing[0]), float(pixel_spacing[1]), slice_thickness),
            "num_slices": len(slices),
            "modality": first_slice.Modality if hasattr(first_slice, 'Modality') else "CT",
        }
        
        logger.debug(f"Loaded volume shape: {volume.shape}, spacing: {metadata['spacing']}")
        return volume, metadata
    
    def _slices_to_hu(self, slices: List) -> np.ndarray:
        """Convert DICOM slices to Hounsfield Units."""
        # Stack pixel arrays
        images = np.stack([s.pixel_array.astype(np.float32) for s in slices])
        
        # Get rescale parameters
        first_slice = slices[0]
        intercept = float(first_slice.RescaleIntercept) if hasattr(first_slice, 'RescaleIntercept') else 0
        slope = float(first_slice.RescaleSlope) if hasattr(first_slice, 'RescaleSlope') else 1
        
        # Apply rescaling
        if slope != 1:
            images = images * slope
        images = images + intercept
        
        return images


def load_dicom_series(
    dicom_dir: Union[str, Path],
    backend: str = "auto",
) -> Tuple[np.ndarray, dict]:
    """
    Convenience function to load a DICOM series.
    
    Args:
        dicom_dir: Path to DICOM directory
        backend: 'pydicom', 'sitk', or 'auto'
        
    Returns:
        volume: 3D numpy array in HU
        metadata: Dictionary with spacing and other info
    """
    loader = DicomLoader(backend=backend)
    return loader.load_series(dicom_dir)
