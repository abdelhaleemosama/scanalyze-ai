"""DICOM loading utilities with multi-series support."""

import logging
from pathlib import Path
from typing import Tuple, Optional, List, Dict, Union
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

try:
    from .series_utils import discover_candidate_series, load_valid_series as load_patient_valid_series
except Exception:
    discover_candidate_series = None
    load_patient_valid_series = None


def _series_priority(num_slices: int, image_type: List[str]) -> Tuple[int, int]:
    """
    Return a sort key for series selection.
    Higher is better: (is_original_primary, num_slices).
    """
    is_original = int(
        "ORIGINAL" in image_type and "PRIMARY" in image_type
    )
    return (is_original, num_slices)


class DicomLoader:
    """
    Load DICOM series and convert to numpy arrays.
    Supports both pydicom and SimpleITK backends.
    Handles multi-series patient folders by selecting the best series.
    """

    def __init__(self, backend: str = "auto"):
        """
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

    def list_series(self, dicom_dir: Union[str, Path]) -> List[Dict]:
        """
        List all DICOM series found in a directory.

        Returns:
            List of dicts: [{"series_id", "num_slices", "description", "image_type"}]
        """
        dicom_dir = Path(dicom_dir)
        if self.backend == "sitk":
            return self._list_series_sitk(dicom_dir)
        else:
            return self._list_series_pydicom(dicom_dir)

    def load_valid_series(
        self,
        dicom_dir: Union[str, Path],
        max_series_count: Optional[int] = None,
        allow_fallback: bool = True,
    ) -> List[Dict]:
        """Load accepted patient-level CT series with fallback to best available."""
        dicom_dir = Path(dicom_dir)
        if load_patient_valid_series is None:
            volume, metadata = self.load_series(dicom_dir)
            metadata.setdefault("fallback_used", True)
            metadata.setdefault("selection_warnings", []).append(
                "series_utils unavailable; used legacy best-series loader"
            )
            return [{"volume": volume, "metadata": metadata}]
        return load_patient_valid_series(
            dicom_dir,
            max_series_count=max_series_count,
            allow_fallback=allow_fallback,
        )

    def load_series(self, dicom_dir: Union[str, Path]) -> Tuple[np.ndarray, dict]:
        """
        Load the best DICOM series from a directory.

        When multiple series are present, selects the one with the most slices,
        preferring ORIGINAL/PRIMARY image type. Logs a warning when multiple
        series are found.

        Returns:
            volume: 3D numpy array in HU (D, H, W)
            metadata: dict with spacing, origin, direction, num_slices, series_id
        """
        dicom_dir = Path(dicom_dir)
        if self.backend == "sitk":
            return self._load_sitk(dicom_dir)
        else:
            return self._load_pydicom(dicom_dir)

    # ── SimpleITK backend ──────────────────────────────────────────────────────

    def _list_series_sitk(self, dicom_dir: Path) -> List[Dict]:
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))
        result = []
        for sid in series_ids:
            files = reader.GetGDCMSeriesFileNames(str(dicom_dir), sid)
            # Read first file for metadata
            file_reader = sitk.ImageFileReader()
            file_reader.SetFileName(files[0])
            file_reader.LoadPrivateTagsOn()
            file_reader.ReadImageInformation()
            image_type = []
            try:
                image_type = file_reader.GetMetaData("0008|0008").split("\\")
            except Exception:
                pass
            description = ""
            try:
                description = file_reader.GetMetaData("0008|103e")
            except Exception:
                pass
            result.append({
                "series_id": sid,
                "num_slices": len(files),
                "description": description.strip(),
                "image_type": image_type,
            })
        return result

    def _load_sitk(self, dicom_dir: Path) -> Tuple[np.ndarray, dict]:
        reader = sitk.ImageSeriesReader()
        series_ids = reader.GetGDCMSeriesIDs(str(dicom_dir))

        if not series_ids:
            raise ValueError(f"No DICOM series found in {dicom_dir}")

        if len(series_ids) > 1:
            # Select best series
            series_info = self._list_series_sitk(dicom_dir)
            best = max(
                series_info,
                key=lambda s: _series_priority(s["num_slices"], s["image_type"]),
            )
            selected_id = best["series_id"]
            logger.warning(
                f"Multiple series found in {dicom_dir.name} ({len(series_ids)} series). "
                f"Selected series '{selected_id}' with {best['num_slices']} slices "
                f"(type: {best['image_type']})."
            )
        else:
            selected_id = series_ids[0]

        dicom_files = reader.GetGDCMSeriesFileNames(str(dicom_dir), selected_id)
        reader.SetFileNames(dicom_files)
        image = reader.Execute()

        volume = sitk.GetArrayFromImage(image)
        metadata = {
            "spacing": image.GetSpacing(),  # (W, H, D) in SimpleITK
            "origin": image.GetOrigin(),
            "direction": image.GetDirection(),
            "size": image.GetSize(),
            "num_slices": volume.shape[0],
            "series_id": selected_id,
        }

        logger.debug(f"Loaded volume shape: {volume.shape}, spacing: {metadata['spacing']}")
        return volume.astype(np.float32), metadata

    # ── pydicom backend ────────────────────────────────────────────────────────

    def _list_series_pydicom(self, dicom_dir: Path) -> List[Dict]:
        if discover_candidate_series is not None:
            return [
                {
                    "series_id": candidate.get("series_instance_uid") or candidate["series_key"],
                    "series_key": candidate["series_key"],
                    "filename_series_number": candidate.get("filename_series_number"),
                    "num_slices": candidate["slice_count"],
                    "description": str(candidate.get("series_description", "")).strip(),
                    "image_type": candidate.get("image_type", []),
                }
                for candidate in discover_candidate_series(dicom_dir)
            ]

        dcm_files = list(dicom_dir.rglob("*.dcm"))
        if not dcm_files:
            dcm_files = [f for f in dicom_dir.rglob("*") if f.is_file()]

        series_map: Dict[str, List] = {}
        for f in dcm_files:
            try:
                ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
                sid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
                series_map.setdefault(sid, []).append(ds)
            except Exception:
                pass

        result = []
        for sid, slices in series_map.items():
            image_type = list(getattr(slices[0], "ImageType", []))
            description = str(getattr(slices[0], "SeriesDescription", ""))
            result.append({
                "series_id": sid,
                "num_slices": len(slices),
                "description": description.strip(),
                "image_type": image_type,
            })
        return result

    def _load_pydicom(self, dicom_dir: Path) -> Tuple[np.ndarray, dict]:
        dcm_files = list(dicom_dir.rglob("*.dcm"))
        if not dcm_files:
            dcm_files = [f for f in dicom_dir.rglob("*") if f.is_file()]

        if not dcm_files:
            raise ValueError(f"No DICOM files found in {dicom_dir}")

        # Load all slices
        all_slices = []
        for dcm_path in dcm_files:
            try:
                ds = pydicom.dcmread(str(dcm_path))
                all_slices.append(ds)
            except Exception as e:
                logger.warning(f"Failed to read {dcm_path}: {e}")

        if not all_slices:
            raise ValueError(f"No valid DICOM files in {dicom_dir}")

        # Group by SeriesInstanceUID if available
        has_series_uid = hasattr(all_slices[0], "SeriesInstanceUID")
        if has_series_uid:
            series_map: Dict[str, List] = {}
            for ds in all_slices:
                sid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
                series_map.setdefault(sid, []).append(ds)

            if len(series_map) > 1:
                # Select best series
                series_info = [
                    {
                        "series_id": sid,
                        "num_slices": len(slices),
                        "image_type": list(getattr(slices[0], "ImageType", [])),
                        "slices": slices,
                    }
                    for sid, slices in series_map.items()
                ]
                best = max(
                    series_info,
                    key=lambda s: _series_priority(s["num_slices"], s["image_type"]),
                )
                logger.warning(
                    f"Multiple series found in {dicom_dir.name} ({len(series_map)} series). "
                    f"Selected series '{best['series_id']}' with {best['num_slices']} slices."
                )
                slices = best["slices"]
                selected_id = best["series_id"]
            else:
                slices = all_slices
                selected_id = list(series_map.keys())[0]
        else:
            # No SeriesInstanceUID — use all slices
            slices = all_slices
            selected_id = "unknown"

        # Sort by slice location
        slices.sort(
            key=lambda x: (
                float(x.ImagePositionPatient[2])
                if hasattr(x, "ImagePositionPatient")
                else float(getattr(x, "InstanceNumber", 0))
            )
        )

        volume = self._slices_to_hu(slices)

        first_slice = slices[0]
        pixel_spacing = getattr(first_slice, "PixelSpacing", [1.0, 1.0])
        if len(slices) > 1:
            slice_thickness = (
                abs(
                    float(slices[1].ImagePositionPatient[2])
                    - float(slices[0].ImagePositionPatient[2])
                )
                if hasattr(slices[0], "ImagePositionPatient")
                else float(getattr(first_slice, "SliceThickness", 1.0))
            )
        else:
            slice_thickness = float(getattr(first_slice, "SliceThickness", 1.0))

        metadata = {
            "spacing": (float(pixel_spacing[0]), float(pixel_spacing[1]), slice_thickness),
            "num_slices": len(slices),
            "modality": str(getattr(first_slice, "Modality", "CT")),
            "series_id": selected_id,
        }
        if hasattr(first_slice, "ImagePositionPatient"):
            metadata["image_position_patient"] = [
                float(value) for value in first_slice.ImagePositionPatient[:3]
            ]
            metadata["slice_positions_patient"] = [
                [float(value) for value in item.ImagePositionPatient[:3]]
                for item in slices
                if hasattr(item, "ImagePositionPatient")
            ]
        if hasattr(first_slice, "ImageOrientationPatient"):
            metadata["image_orientation_patient"] = [
                float(value) for value in first_slice.ImageOrientationPatient[:6]
            ]
        if hasattr(first_slice, "FrameOfReferenceUID"):
            metadata["frame_of_reference_uid"] = str(first_slice.FrameOfReferenceUID)
        if hasattr(first_slice, "SeriesInstanceUID"):
            metadata["series_instance_uid"] = str(first_slice.SeriesInstanceUID)

        logger.debug(f"Loaded volume shape: {volume.shape}, spacing: {metadata['spacing']}")
        return volume, metadata

    def _slices_to_hu(self, slices: List) -> np.ndarray:
        """Convert DICOM slices to Hounsfield Units."""
        images = np.stack([s.pixel_array.astype(np.float32) for s in slices])
        first_slice = slices[0]
        intercept = float(getattr(first_slice, "RescaleIntercept", 0))
        slope = float(getattr(first_slice, "RescaleSlope", 1))
        if slope != 1:
            images = images * slope
        images = images + intercept
        return images


def load_dicom_series(
    dicom_dir: Union[str, Path],
    backend: str = "auto",
) -> Tuple[np.ndarray, dict]:
    """Convenience function to load a DICOM series."""
    loader = DicomLoader(backend=backend)
    return loader.load_series(dicom_dir)
