"""
Main preprocessor that orchestrates the full preprocessing pipeline.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union
import logging
import json

from .dicom_loader import DicomLoader, load_dicom_series
from .windowing import apply_lung_window, apply_mediastinum_window
from .volume_processor import VolumeProcessor
from .radiomics_extractor import (
    RadiomicsExtractor,
    create_lung_mask,
    named_extraction_config_hash,
    unavailable_named_records,
)
from .case_package import write_case_package
from .patch_planner import PatchPlanConfig

logger = logging.getLogger(__name__)


class Preprocessor:
    """
    Full preprocessing pipeline for CT scans.
    
    Pipeline:
    1. Load DICOM series
    2. Apply windowing (lung + mediastinum)
    3. Resample to target spacing
    4. Resize to target shape
    5. Extract radiomics features
    6. Save preprocessed data
    """
    
    def __init__(
        self,
        target_spacing: Tuple[float, float, float] = (1.5, 1.0, 1.0),
        target_shape: Tuple[int, int, int] = (128, 256, 256),
        radiomics_dim: int = 1500,
        extract_radiomics: bool = True,
        dicom_backend: str = "auto",
        report_parser=None,  # Optional[ReportNLPParser]
        multi_series: bool = True,
        max_series_count: int = 4,
        patch_shape: Tuple[int, int, int] = (96, 160, 160),
        patch_overlap: Tuple[int, int, int] = (32, 48, 48),
        input_mode: str = "patch_case_package",
    ):
        """
        Initialize the preprocessor.
        
        Args:
            target_spacing: Target voxel spacing (D, H, W) in mm
            target_shape: Target volume shape (D, H, W)
            radiomics_dim: Number of radiomics features
            extract_radiomics: Whether to extract radiomics features
            dicom_backend: DICOM loading backend
            report_parser: Optional ReportNLPParser for enriching report JSONs
        """
        self.target_spacing = target_spacing
        self.target_shape = target_shape
        self.radiomics_dim = radiomics_dim
        self.extract_radiomics = extract_radiomics
        self.report_parser = report_parser
        self.multi_series = multi_series
        self.max_series_count = max(1, int(max_series_count))
        self.patch_config = PatchPlanConfig(
            patch_shape_dhw=tuple(patch_shape),
            overlap_dhw=tuple(patch_overlap),
        )
        if input_mode not in {"patch_case_package", "legacy_npz"}:
            raise ValueError(f"Unsupported preprocessing input_mode: {input_mode}")
        self.input_mode = input_mode

        self.dicom_loader = DicomLoader(backend=dicom_backend)
        self.volume_processor = VolumeProcessor(
            target_spacing=target_spacing,
            target_shape=target_shape,
        )
        
        if extract_radiomics:
            self.radiomics_extractor = RadiomicsExtractor()
            logger.info(f"Radiomics backend: Level {self.radiomics_extractor.level} "
                        f"({'TotalSegmentator+pyradiomics' if self.radiomics_extractor.level == 1 else 'HU-masks+pyradiomics' if self.radiomics_extractor.level == 2 else 'numpy/scipy fallback'})")
        else:
            self.radiomics_extractor = None
        
        logger.info(
            f"Preprocessor initialized: shape={target_shape}, "
            f"spacing={target_spacing}, radiomics={extract_radiomics}, "
            f"multi_series={multi_series}, max_series_count={self.max_series_count}"
        )

    def _legacy_radiomics(self, volume_hu: np.ndarray, spacing: Sequence[float]) -> np.ndarray:
        if self.extract_radiomics and self.radiomics_extractor:
            radiomics = self.radiomics_extractor.extract(
                volume_hu,
                mask=None,
                spacing=tuple(spacing),
            )
            if len(radiomics) < self.radiomics_dim:
                radiomics = np.pad(radiomics, (0, self.radiomics_dim - len(radiomics)))
            elif len(radiomics) > self.radiomics_dim:
                radiomics = radiomics[:self.radiomics_dim]
            return radiomics.astype(np.float32)
        return np.zeros(self.radiomics_dim, dtype=np.float32)

    def preprocess_case_package(
        self,
        dicom_dir: Union[str, Path],
        output_dir: Union[str, Path],
        metadata: Optional[Dict] = None,
    ) -> Path:
        """Create the new full-coverage physical-patch lineage."""
        dicom_dir = Path(dicom_dir)
        output_dir = Path(output_dir)
        loaded_series = self.dicom_loader.load_valid_series(
            dicom_dir,
            max_series_count=None,
            allow_fallback=False,
        )
        records = []
        for series_index, item in enumerate(loaded_series):
            volume_hu = np.asarray(item["volume"], dtype=np.float32)
            series_metadata = dict(item.get("metadata", {}))
            original_spacing = tuple(series_metadata.get("spacing", (1.0, 1.0, 1.0)))
            transform = self.volume_processor.get_normalized_transform_metadata(
                original_shape=volume_hu.shape,
                original_spacing=original_spacing,
                original_geometry=series_metadata,
            )
            normalized_hu = self.volume_processor.normalize_full_volume(
                volume_hu,
                original_spacing,
            )
            series_id_value = (
                series_metadata.get("series_id")
                or series_metadata.get("series_instance_uid")
            )
            if not series_id_value:
                raise ValueError("Accepted diagnostic series lacks a stable series ID")
            series_id = str(series_id_value)
            radiomics_records = (
                self.radiomics_extractor.extract_named(
                    series_id=series_id,
                    volume=normalized_hu,
                    spacing=tuple(self.target_spacing),
                    representative_acquisition=series_index == 0,
                    geometry_valid=transform.get(
                        "normalized_dhw_to_patient_affine"
                    ) is not None,
                )
                if self.extract_radiomics and self.radiomics_extractor
                else unavailable_named_records(
                    series_id,
                    "not_applicable",
                    named_extraction_config_hash(spacing=tuple(self.target_spacing)),
                )
            )
            records.append({
                "series_id": series_id,
                "lung_window": apply_lung_window(normalized_hu),
                "mediastinum_window": apply_mediastinum_window(normalized_hu),
                "radiomics_records": radiomics_records,
                "target_spacing_dhw": self.target_spacing,
                "transform": transform,
                "source_slice_references": series_metadata.get(
                    "source_slice_references", []
                ),
                "quality": {
                    "fallback_used": bool(series_metadata.get("fallback_used")),
                    "selection_warnings": series_metadata.get(
                        "selection_warnings", []
                    ),
                    "series_routing_audit": series_metadata.get(
                        "series_routing_audit", []
                    ),
                    "series_role": series_metadata.get("series_role"),
                    "study_instance_uid": series_metadata.get("study_instance_uid"),
                    "series_instance_uid": series_metadata.get("series_instance_uid"),
                    "coordinate_ordering": series_metadata.get("coordinate_ordering"),
                },
            })
        if not records:
            raise ValueError(f"No accepted diagnostic series for {dicom_dir}")
        case_metadata = dict(metadata or {})
        case_metadata["source_dicom_dir"] = str(dicom_dir)
        case_metadata["legacy_npz_compatible"] = False
        return write_case_package(
            output_dir=output_dir,
            case_id=str(case_metadata.get("case_id") or dicom_dir.name),
            series_records=records,
            patch_config=self.patch_config,
            case_metadata=case_metadata,
        )

    def _json_bytes(self, value) -> np.ndarray:
        return np.array(json.dumps(value, default=str).encode('utf-8'))

    def _preprocess_volume(self, volume_hu: np.ndarray, metadata: Dict) -> Dict[str, np.ndarray]:
        original_shape = volume_hu.shape
        original_spacing = metadata.get('spacing', (1.0, 1.0, 1.0))

        transform_metadata = None
        try:
            transform_metadata = self.volume_processor.get_transform_metadata(
                original_shape=original_shape,
                original_spacing=original_spacing,
                original_geometry=metadata,
                resample=True,
                resize=True,
            )
        except Exception as e:
            logger.warning(
                "Failed to build transform metadata; continuing preprocessing without it: %s",
                e,
            )

        if self.extract_radiomics and self.radiomics_extractor:
            radiomics = self.radiomics_extractor.extract(
                volume_hu,
                mask=None,
                spacing=tuple(original_spacing),
            )
            if len(radiomics) < self.radiomics_dim:
                radiomics = np.pad(radiomics, (0, self.radiomics_dim - len(radiomics)))
            elif len(radiomics) > self.radiomics_dim:
                radiomics = radiomics[:self.radiomics_dim]
        else:
            radiomics = np.zeros(self.radiomics_dim, dtype=np.float32)

        lung_window = apply_lung_window(volume_hu)
        mediastinum_window = apply_mediastinum_window(volume_hu)

        lung_window = self.volume_processor.process(
            lung_window, original_spacing, resample=True, resize=True
        )
        mediastinum_window = self.volume_processor.process(
            mediastinum_window, original_spacing, resample=True, resize=True
        )

        result = {
            'lung_window': lung_window.astype(np.float32),
            'mediastinum_window': mediastinum_window.astype(np.float32),
            'radiomics': radiomics.astype(np.float32),
            'original_shape': np.array(original_shape),
            'original_spacing': np.array(original_spacing),
        }
        if transform_metadata is not None:
            try:
                result['transform_metadata'] = np.array(
                    json.dumps(transform_metadata).encode('utf-8')
                )
            except Exception as e:
                logger.warning(
                    "Failed to serialize transform metadata; continuing without it: %s",
                    e,
                )
        return result

    def preprocess(
        self,
        dicom_dir: Union[str, Path],
    ) -> Dict[str, np.ndarray]:
        """
        Preprocess a single patient scan directory.

        Legacy keys are preserved. New multi-series keys are fixed-size arrays:
        lung_window_series, mediastinum_window_series, radiomics_series,
        and series_mask.
        """
        dicom_dir = Path(dicom_dir)
        logger.info(f"Preprocessing: {dicom_dir}")

        loaded_series = []
        patient_warnings = []
        if self.multi_series and hasattr(self.dicom_loader, "load_valid_series"):
            try:
                loaded_series = self.dicom_loader.load_valid_series(
                    dicom_dir,
                    max_series_count=self.max_series_count,
                )
            except Exception as e:
                patient_warnings.append(
                    f"Multi-series loading failed; trying legacy best-series fallback: {e}"
                )

        if not loaded_series:
            volume_hu, metadata = self.dicom_loader.load_series(dicom_dir)
            metadata = dict(metadata)
            metadata.setdefault("fallback_used", True)
            metadata.setdefault("selection_warnings", []).extend(patient_warnings)
            loaded_series = [{"volume": volume_hu, "metadata": metadata}]

        series_data = []
        series_metadata = []
        for item in loaded_series[:self.max_series_count]:
            metadata = dict(item.get("metadata", {}))
            try:
                processed = self._preprocess_volume(item["volume"], metadata)
                series_data.append(processed)
                series_metadata.append(metadata)
            except Exception as e:
                patient_warnings.append(
                    f"Failed to preprocess series {metadata.get('series_id', '<unknown>')}: {e}"
                )

        if not series_data:
            raise ValueError(
                f"No series could be preprocessed for {dicom_dir}; warnings={patient_warnings}"
            )

        result = dict(series_data[0])

        lung_series = np.zeros((self.max_series_count, *self.target_shape), dtype=np.float32)
        mediastinum_series = np.zeros_like(lung_series)
        radiomics_series = np.zeros((self.max_series_count, self.radiomics_dim), dtype=np.float32)
        series_mask = np.zeros((self.max_series_count,), dtype=np.float32)

        for index, processed in enumerate(series_data[:self.max_series_count]):
            lung_series[index] = processed['lung_window'].astype(np.float32)
            mediastinum_series[index] = processed['mediastinum_window'].astype(np.float32)
            radiomics_series[index] = processed['radiomics'].astype(np.float32)
            series_mask[index] = 1.0

        result['lung_window_series'] = lung_series
        result['mediastinum_window_series'] = mediastinum_series
        result['radiomics_series'] = radiomics_series
        result['series_mask'] = series_mask
        result['series_metadata'] = self._json_bytes(series_metadata)
        result['patient_metadata'] = self._json_bytes({
            "input_mode": "multi_series_patient",
            "max_series_count": self.max_series_count,
            "series_count": int(series_mask.sum()),
            "fallback_used": any(bool(m.get("fallback_used")) for m in series_metadata),
            "warnings": patient_warnings,
        })

        logger.debug(
            "Final shape: legacy=%s, series=%s",
            result['lung_window'].shape,
            result['lung_window_series'].shape,
        )
        return result

    def preprocess_and_save(
        self,
        dicom_dir: Union[str, Path],
        output_path: Union[str, Path],
        metadata: Optional[Dict] = None,
    ) -> Path:
        """
        Preprocess a case and save to .npz file.
        
        Args:
            dicom_dir: Path to DICOM directory
            output_path: Path for output .npz file
            metadata: Optional additional metadata to save
            
        Returns:
            Path to saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Preprocess
        data = self.preprocess(dicom_dir)
        
        # Add metadata
        if metadata:
            for key, value in metadata.items():
                if isinstance(value, str):
                    # Save strings as bytes
                    data[key] = np.array(value.encode('utf-8'))
                elif isinstance(value, (int, float)):
                    data[key] = np.array(value)
        
        # Save
        np.savez_compressed(output_path, **data)
        logger.info(f"Saved preprocessed data to: {output_path}")
        
        return output_path


    def preprocess_and_save_with_report(
        self,
        dicom_dir: Union[str, Path],
        report_path: Union[str, Path],
        output_npz_path: Union[str, Path],
        output_report_json_path: Union[str, Path],
    ) -> Tuple[Path, Path]:
        """
        Preprocess a DICOM scan and enrich its associated report with NLP parsing.

        Steps:
        1. Preprocess the DICOM and save a case package or legacy .npz
        2. Read the report file (.txt or .json)
        3. If diagnosis or findings are missing, run report_parser.enrich_report_json()
        4. Save the enriched report as .json

        Args:
            dicom_dir: Path to DICOM directory
            report_path: Path to report file (.txt or .json)
            output_npz_path: Destination case-package directory or legacy .npz
            output_report_json_path: Destination for enriched report .json

        Returns:
            (preprocessed_path, report_json_path)
        """
        report_path = Path(report_path)
        output_report_json_path = Path(output_report_json_path)

        # 1. Preprocess scan. NPZ is retained only for explicit legacy callers.
        output_preprocessed_path = Path(output_npz_path)
        if output_preprocessed_path.suffix.lower() == ".npz":
            preprocessed_path = self.preprocess_and_save(
                dicom_dir, output_preprocessed_path
            )
        else:
            preprocessed_path = self.preprocess_case_package(
                dicom_dir,
                output_preprocessed_path,
                metadata={"case_id": Path(dicom_dir).name},
            )

        # 2. Read report
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report_data = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to read approved report {report_path}: {e}") from e

        # Normalise raw .txt format without removing or rewriting approved text.
        if "findings_text" not in report_data and isinstance(report_data.get("findings"), str):
            raw_findings = report_data.get("findings", "")
            raw_opinion = report_data.get("opinion", "")
            if isinstance(raw_findings, str):
                report_data["findings_text"] = raw_findings
                report_data["opinion_text"] = raw_opinion
                report_data["approved_report"] = {
                    "findings": raw_findings,
                    "opinion": raw_opinion,
                }
                report_data.setdefault("diagnosis", "")

        # 3. Enrich with NLP parser if available and needed
        if self.report_parser is not None:
            report_data = self.report_parser.enrich_report_json(report_data)
        else:
            raise ValueError("A report parser is required to create training report supervision")

        # 4. Save enriched report
        if __package__ and __package__.startswith("scanalyze_ai_runtime."):
            from ..data.report_schema import validate_structured_report
        else:
            from data.report_schema import validate_structured_report
        validate_structured_report(report_data)
        output_report_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        logger.info(f"Saved enriched report to: {output_report_json_path}")
        return preprocessed_path, output_report_json_path


def preprocess_case(
    dicom_dir: Union[str, Path],
    output_path: Optional[Union[str, Path]] = None,
    target_shape: Tuple[int, int, int] = (128, 256, 256),
    extract_radiomics: bool = True,
) -> Union[Dict[str, np.ndarray], Path]:
    """
    Convenience function to preprocess a single case.
    
    Args:
        dicom_dir: Path to DICOM directory
        output_path: If provided, saves to this path
        target_shape: Target volume shape
        extract_radiomics: Whether to extract radiomics
        
    Returns:
        Preprocessed data dict, or path to saved file
    """
    preprocessor = Preprocessor(
        target_shape=target_shape,
        extract_radiomics=extract_radiomics,
    )
    
    if output_path:
        output_path = Path(output_path)
        if output_path.suffix.lower() == ".npz":
            return preprocessor.preprocess_and_save(dicom_dir, output_path)
        return preprocessor.preprocess_case_package(dicom_dir, output_path)
    else:
        return preprocessor.preprocess(dicom_dir)


def preprocess_dataset(
    data_dir: Union[str, Path],
    output_dir: Union[str, Path],
    dataset_type: str = "tier1",
    target_shape: Tuple[int, int, int] = (128, 256, 256),
    num_workers: int = 1,
) -> Dict[str, int]:
    """
    Preprocess an entire dataset.
    
    Args:
        data_dir: Root data directory
        output_dir: Output directory for preprocessed files
        dataset_type: 'tier1' (folder structure) or 'tier2' (with reports)
        target_shape: Target volume shape
        num_workers: Number of parallel workers
        
    Returns:
        Statistics dictionary
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from tqdm import tqdm
    
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    preprocessor = Preprocessor(target_shape=target_shape)
    
    # Find all cases
    cases = []
    if dataset_type == "tier1":
        # Tier1: folder structure (diagnosis/case_id/)
        for diagnosis_dir in data_dir.iterdir():
            if diagnosis_dir.is_dir():
                diagnosis = diagnosis_dir.name
                for case_dir in diagnosis_dir.iterdir():
                    if case_dir.is_dir():
                        cases.append({
                            'dicom_dir': case_dir,
                            'diagnosis': diagnosis,
                            'case_id': case_dir.name,
                            'output_path': output_dir / diagnosis / case_dir.name,
                        })
    else:
        # Tier2: scans/ and reports/ structure
        scans_dir = data_dir / "scans"
        for case_dir in scans_dir.iterdir():
            if case_dir.is_dir():
                cases.append({
                    'dicom_dir': case_dir,
                    'case_id': case_dir.name,
                    'output_path': output_dir / case_dir.name,
                })
    
    logger.info(f"Found {len(cases)} cases to preprocess")
    
    # Process
    stats = {'success': 0, 'failed': 0, 'total': len(cases)}
    
    def process_case(case_info):
        try:
            metadata = {'diagnosis': case_info.get('diagnosis', ''), 'case_id': case_info['case_id']}
            preprocessor.preprocess_case_package(
                case_info['dicom_dir'],
                case_info['output_path'],
                metadata=metadata,
            )
            return True
        except Exception as e:
            logger.error(f"Failed to process {case_info['case_id']}: {e}")
            return False
    
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(process_case, c): c for c in cases}
            for future in tqdm(as_completed(futures), total=len(cases), desc="Preprocessing"):
                if future.result():
                    stats['success'] += 1
                else:
                    stats['failed'] += 1
    else:
        for case_info in tqdm(cases, desc="Preprocessing"):
            if process_case(case_info):
                stats['success'] += 1
            else:
                stats['failed'] += 1
    
    logger.info(f"Preprocessing complete: {stats['success']}/{stats['total']} successful")
    return stats
