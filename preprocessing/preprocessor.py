"""
Main preprocessor that orchestrates the full preprocessing pipeline.
"""

import numpy as np
from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import logging
import json

from .dicom_loader import DicomLoader, load_dicom_series
from .windowing import apply_lung_window, apply_mediastinum_window
from .volume_processor import VolumeProcessor
from .radiomics_extractor import RadiomicsExtractor, create_lung_mask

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
            f"spacing={target_spacing}, radiomics={extract_radiomics}"
        )
    
    def preprocess(
        self,
        dicom_dir: Union[str, Path],
    ) -> Dict[str, np.ndarray]:
        """
        Preprocess a single case.
        
        Args:
            dicom_dir: Path to directory containing DICOM files
            
        Returns:
            Dictionary with preprocessed data:
            - 'lung_window': Lung-windowed volume
            - 'mediastinum_window': Mediastinum-windowed volume
            - 'radiomics': Radiomics feature vector
            - 'original_shape': Original volume shape
            - 'original_spacing': Original voxel spacing
        """
        dicom_dir = Path(dicom_dir)
        logger.info(f"Preprocessing: {dicom_dir}")
        
        # 1. Load DICOM
        volume_hu, metadata = self.dicom_loader.load_series(dicom_dir)
        original_shape = volume_hu.shape
        original_spacing = metadata.get('spacing', (1.0, 1.0, 1.0))
        
        logger.debug(f"Loaded volume: shape={original_shape}, spacing={original_spacing}")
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
        
        # 2. Extract radiomics on original HU volume before windowing.
        #    Pass spacing so TotalSegmentator and pyradiomics shape features are correct.
        #    Level 1: TotalSegmentator per-organ masks + pyradiomics
        #    Level 2: HU-threshold masks + pyradiomics
        #    Level 3: pure numpy/scipy fallback
        if self.extract_radiomics and self.radiomics_extractor:
            radiomics = self.radiomics_extractor.extract(
                volume_hu,
                mask=None,          # Level 1 generates its own masks via TotalSegmentator
                spacing=tuple(original_spacing),
            )
            if len(radiomics) < self.radiomics_dim:
                radiomics = np.pad(radiomics, (0, self.radiomics_dim - len(radiomics)))
            elif len(radiomics) > self.radiomics_dim:
                radiomics = radiomics[:self.radiomics_dim]
        else:
            radiomics = np.zeros(self.radiomics_dim, dtype=np.float32)
        
        # 3. Apply windowing
        lung_window = apply_lung_window(volume_hu)
        mediastinum_window = apply_mediastinum_window(volume_hu)
        
        # 4. Resample and resize
        lung_window = self.volume_processor.process(
            lung_window, original_spacing, resample=True, resize=True
        )
        mediastinum_window = self.volume_processor.process(
            mediastinum_window, original_spacing, resample=True, resize=True
        )
        
        logger.debug(f"Final shape: {lung_window.shape}")
        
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
        1. Preprocess the DICOM and save as .npz
        2. Read the report file (.txt or .json)
        3. If diagnosis or findings are missing, run report_parser.enrich_report_json()
        4. Save the enriched report as .json

        Args:
            dicom_dir: Path to DICOM directory
            report_path: Path to report file (.txt or .json)
            output_npz_path: Destination for preprocessed .npz
            output_report_json_path: Destination for enriched report .json

        Returns:
            (npz_path, report_json_path)
        """
        report_path = Path(report_path)
        output_report_json_path = Path(output_report_json_path)

        # 1. Preprocess scan
        npz_path = self.preprocess_and_save(dicom_dir, output_npz_path)

        # 2. Read report
        try:
            with open(report_path, "r", encoding="utf-8") as f:
                report_data = json.load(f)
        except Exception as e:
            logger.error(f"Failed to read report {report_path}: {e}")
            return npz_path, output_report_json_path

        # Normalise raw .txt format (findings/opinion keys → findings_text/opinion_text)
        if "findings_text" not in report_data and "findings" in report_data:
            raw_findings = report_data.pop("findings", "")
            raw_opinion = report_data.pop("opinion", "")
            if isinstance(raw_findings, str):
                report_data["findings_text"] = raw_findings
                report_data["opinion_text"] = raw_opinion
                report_data["findings"] = {}
                report_data.setdefault("diagnosis", "")

        # 3. Enrich with NLP parser if available and needed
        if self.report_parser is not None:
            report_data = self.report_parser.enrich_report_json(report_data)
        else:
            logger.debug("No report_parser set; skipping NLP enrichment")

        # 4. Save enriched report
        output_report_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_report_json_path, "w", encoding="utf-8") as f:
            json.dump(report_data, f, indent=2)

        logger.info(f"Saved enriched report to: {output_report_json_path}")
        return npz_path, output_report_json_path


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
        return preprocessor.preprocess_and_save(dicom_dir, output_path)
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
                            'output_path': output_dir / diagnosis / f"{case_dir.name}.npz",
                        })
    else:
        # Tier2: scans/ and reports/ structure
        scans_dir = data_dir / "scans"
        for case_dir in scans_dir.iterdir():
            if case_dir.is_dir():
                cases.append({
                    'dicom_dir': case_dir,
                    'case_id': case_dir.name,
                    'output_path': output_dir / f"{case_dir.name}.npz",
                })
    
    logger.info(f"Found {len(cases)} cases to preprocess")
    
    # Process
    stats = {'success': 0, 'failed': 0, 'total': len(cases)}
    
    def process_case(case_info):
        try:
            metadata = {'diagnosis': case_info.get('diagnosis', ''), 'case_id': case_info['case_id']}
            preprocessor.preprocess_and_save(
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
