"""Dataset classes for Tier 1 and Tier 2 training."""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, Optional, List, Callable, Tuple, TYPE_CHECKING
import json
import logging

from .report_schema import approved_report_text, assertion_targets, validate_structured_report

_RUNTIME_NAMESPACE = bool(
    __package__ and __package__.startswith("scanalyze_ai_runtime.")
)
if _RUNTIME_NAMESPACE:
    from ..knowledge_graph.soft_label_generator import SoftLabelGenerator
    from ..knowledge_graph.diagnosis_finding_mappings import (
        normalize_diagnosis_name,
        get_diagnosis_index,
    )
    from ..preprocessing.case_package import (
        COMPLETE_MARKER,
        PatchCasePackageReader,
        is_case_package,
    )
else:
    from knowledge_graph.soft_label_generator import SoftLabelGenerator
    from knowledge_graph.diagnosis_finding_mappings import (
        normalize_diagnosis_name,
        get_diagnosis_index,
    )
    from preprocessing.case_package import (
        COMPLETE_MARKER,
        PatchCasePackageReader,
        is_case_package,
    )

if TYPE_CHECKING:
    if _RUNTIME_NAMESPACE:
        from ..knowledge_graph.data_registry import DataRegistry
    else:
        from knowledge_graph.data_registry import DataRegistry

logger = logging.getLogger(__name__)


DEFAULT_MAX_SERIES_COUNT = 4


def _squeeze_optional_channel(volume: np.ndarray) -> np.ndarray:
    if volume.ndim == 4 and volume.shape[0] == 1:
        return volume[0]
    if volume.ndim == 5 and volume.shape[1] == 1:
        return volume[:, 0]
    return volume


def _load_patient_series_arrays(data, max_series_count: int = DEFAULT_MAX_SERIES_COUNT):
    max_series_count = max(1, int(max_series_count))
    if 'lung_window_series' in data and 'mediastinum_window_series' in data and 'radiomics_series' in data:
        lung = _squeeze_optional_channel(data['lung_window_series'].astype(np.float32))
        mediastinum = _squeeze_optional_channel(data['mediastinum_window_series'].astype(np.float32))
        radiomics = data['radiomics_series'].astype(np.float32)
        mask = data['series_mask'].astype(np.float32) if 'series_mask' in data else np.ones(lung.shape[0], dtype=np.float32)
    else:
        lung = _squeeze_optional_channel(data['lung_window'].astype(np.float32))[None, ...]
        mediastinum = _squeeze_optional_channel(data['mediastinum_window'].astype(np.float32))[None, ...]
        legacy_radiomics = data['radiomics'].astype(np.float32)
        radiomics = legacy_radiomics.reshape(-1) if legacy_radiomics.ndim > 1 else legacy_radiomics
        radiomics = radiomics[None, ...]
        mask = np.ones((1,), dtype=np.float32)

    if lung.ndim != 4 or mediastinum.ndim != 4:
        raise ValueError(f"Expected series window arrays with shape [S,D,H,W], got {lung.shape} and {mediastinum.shape}")
    if radiomics.ndim != 2:
        raise ValueError(f"Expected radiomics array with shape [S,F], got {radiomics.shape}")

    lung_out = np.zeros((max_series_count, *lung.shape[-3:]), dtype=np.float32)
    mediastinum_out = np.zeros_like(lung_out)
    radiomics_out = np.zeros((max_series_count, radiomics.shape[-1]), dtype=np.float32)
    mask_out = np.zeros((max_series_count,), dtype=np.float32)
    count = min(max_series_count, lung.shape[0])
    lung_out[:count] = lung[:count]
    mediastinum_out[:count] = mediastinum[:count]
    radiomics_out[:count] = radiomics[:count]
    mask_out[:count] = mask[:count]
    return lung_out, mediastinum_out, radiomics_out, mask_out


def _discover_case_packages(data_dir: Path) -> List[Path]:
    return sorted(
        marker.parent
        for marker in data_dir.rglob(COMPLETE_MARKER)
        if is_case_package(marker.parent)
    )


def _validate_single_input_lineage(data_dir: Path, packages: List[Path]) -> None:
    legacy_npz = list(data_dir.rglob("*.npz"))
    if packages and legacy_npz:
        raise ValueError(
            "Refusing to mix full-coverage case packages with legacy center-cropped NPZ files"
        )


def _enforce_input_mode(
    data_dir: Path,
    packages: List[Path],
    expected_input_mode: Optional[str],
) -> None:
    if expected_input_mode not in {None, "patch_case_package", "legacy_npz"}:
        raise ValueError(f"Unsupported expected_input_mode: {expected_input_mode}")
    if expected_input_mode == "patch_case_package" and not packages:
        raise ValueError(
            f"patch_case_package mode requires completed case packages in {data_dir}"
        )
    if expected_input_mode == "legacy_npz" and packages:
        raise ValueError(
            f"legacy_npz mode cannot read full-coverage case packages in {data_dir}"
        )


def _load_model_input(
    path: str,
    max_series_count: int,
    radiomics_normalization_path: Optional[str] = None,
    radiomics_feature_buckets: int = 8192,
    radiomics_anatomy_buckets: int = 512,
) -> Dict:
    input_path = Path(path)
    if input_path.is_dir():
        return PatchCasePackageReader(
            input_path,
            normalization_artifact_path=radiomics_normalization_path,
            feature_buckets=radiomics_feature_buckets,
            anatomy_buckets=radiomics_anatomy_buckets,
        ).read_all_model_inputs()
    data = np.load(input_path)
    lung, mediastinum, radiomics, series_mask = _load_patient_series_arrays(
        data,
        max_series_count=max_series_count,
    )
    return {
        "lung_window": lung,
        "mediastinum_window": mediastinum,
        "radiomics": radiomics,
        "series_mask": series_mask,
    }


def _apply_series_transform(
    transform,
    lung_series,
    mediastinum_series,
    series_mask,
    patch_collection: bool = False,
):
    if transform is None:
        return lung_series, mediastinum_series
    if patch_collection and hasattr(transform, "apply_patch_collection"):
        return transform.apply_patch_collection(lung_series, mediastinum_series)
    lung_aug = lung_series.copy()
    mediastinum_aug = mediastinum_series.copy()
    for index in range(int(series_mask.sum())):
        lung_aug[index], mediastinum_aug[index] = transform(lung_aug[index], mediastinum_aug[index])
    return lung_aug, mediastinum_aug


def _load_report_assertion_targets(report_path: str, finding_to_index: Dict[str, int]):
    with open(report_path, "r", encoding="utf-8") as handle:
        report = json.load(handle)
    validate_structured_report(report)
    if not report["finding_assertions"]:
        raise ValueError(
            f"Report {report_path} has no finding_assertions; run successful report enrichment first"
        )
    targets, loss_mask, assertion_codes = assertion_targets(
        report["finding_assertions"],
        finding_to_index,
    )
    return (
        report,
        np.asarray(targets, dtype=np.float32),
        np.asarray(loss_mask, dtype=np.float32),
        np.asarray(assertion_codes, dtype=np.int64),
    )


def _tokenize_report_text(tokenizer, text: str, max_length: int):
    if tokenizer is None:
        return (
            np.zeros(max_length, dtype=np.int64),
            np.zeros(max_length, dtype=np.int64),
        )
    if hasattr(tokenizer, "__call__"):
        encoding = tokenizer(
            text,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="np",
        )
        return (
            np.asarray(encoding["input_ids"]).squeeze(0).astype(np.int64),
            np.asarray(encoding["attention_mask"]).squeeze(0).astype(np.int64),
        )
    encoding = tokenizer.encode(text, max_length=max_length)
    return (
        np.asarray(encoding["input_ids"], dtype=np.int64),
        np.asarray(encoding["attention_mask"], dtype=np.int64),
    )


class Tier1Dataset(Dataset):
    """
    Dataset for Tier 1 training using findings-only report assertions.
    
    Expected data structure:
    preprocessed_dir/
    ├── DiagnosisName/
    │   ├── case_001.npz
    │   └── case_002.npz
    └── AnotherDiagnosis/
        └── ...
    
    OR (flat structure):
    preprocessed_dir/
    ├── case_001.npz  (with 'diagnosis' metadata inside)
    └── case_002.npz
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        soft_label_generator: Optional[SoftLabelGenerator] = None,
        registry: Optional['DataRegistry'] = None,
        split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 42,
        reports_dir: Optional[str] = None,
        max_series_count: int = DEFAULT_MAX_SERIES_COUNT,
        expected_input_mode: Optional[str] = None,
        radiomics_normalization_path: Optional[str] = None,
        radiomics_feature_buckets: int = 8192,
        radiomics_anatomy_buckets: int = 512,
    ):
        """
        Initialize Tier 1 dataset.
        
        Args:
            data_dir: Path to preprocessed data directory
            split: 'train', 'val', or 'test'
            transform: Optional data augmentation transform
            soft_label_generator: Deprecated compatibility argument; ignored.
            registry: DataRegistry defining stable finding and diagnosis IDs.
            split_ratio: (train, val, test) split ratios
            seed: Random seed for splitting
            reports_dir: Required directory containing enriched report JSON files.
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.registry = registry
        self.reports_dir = Path(reports_dir) if reports_dir else None
        self.max_series_count = max_series_count
        self.expected_input_mode = expected_input_mode
        self.radiomics_normalization_path = radiomics_normalization_path
        self.radiomics_feature_buckets = radiomics_feature_buckets
        self.radiomics_anatomy_buckets = radiomics_anatomy_buckets
        
        if registry is None:
            raise ValueError("Tier1Dataset requires a DataRegistry for stable finding IDs")
        if self.reports_dir is None:
            raise ValueError(
                "Tier1Dataset requires reports_dir with enriched finding_assertions; "
                "diagnosis-derived soft labels are not valid Tier 1 supervision"
            )
        if soft_label_generator is not None:
            logger.warning(
                "soft_label_generator is ignored; Tier 1 supervision comes from findings-only assertions"
            )
        
        # Find all samples
        self.samples = self._find_samples()
        
        # Apply split
        self._apply_split(split_ratio, seed)
        
        logger.info(f"Tier1Dataset ({split}): {len(self.samples)} samples")
    
    def _find_samples(self) -> List[Dict]:
        """Find all preprocessed samples."""
        samples = []
        packages = _discover_case_packages(self.data_dir)
        _validate_single_input_lineage(self.data_dir, packages)
        _enforce_input_mode(self.data_dir, packages, self.expected_input_mode)
        if packages:
            for package in packages:
                case_id = package.name
                report_json = self.reports_dir / f"{case_id}.json"
                if not report_json.exists():
                    raise ValueError(
                        f"No enriched report assertion file for {case_id}: {report_json}"
                    )
                with open(report_json, encoding="utf-8") as handle:
                    report_data = json.load(handle)
                diagnosis = report_data.get("diagnosis") or (
                    package.parent.name if package.parent != self.data_dir else "unknown"
                )
                samples.append({
                    "path": str(package),
                    "report_path": str(report_json),
                    "diagnosis": normalize_diagnosis_name(diagnosis),
                    "case_id": case_id,
                })
            return samples
        
        # Check for folder structure (diagnosis/case.npz).
        has_subfolders = any(
            p.is_dir() for p in self.data_dir.iterdir() 
            if not p.name.startswith('.')
        )
        
        if has_subfolders:
            # Mode 1: Folder structure — diagnosis/case.npz
            for diagnosis_dir in self.data_dir.iterdir():
                if diagnosis_dir.is_dir() and not diagnosis_dir.name.startswith('.'):
                    diagnosis = normalize_diagnosis_name(diagnosis_dir.name)
                    
                    for npz_file in diagnosis_dir.glob("*.npz"):
                        report_json = self.reports_dir / f"{npz_file.stem}.json"
                        if not report_json.exists():
                            raise ValueError(
                                f"No enriched report assertion file for {npz_file.stem}: "
                                f"{report_json}"
                            )
                        samples.append({
                            'path': str(npz_file),
                            'report_path': str(report_json),
                            'diagnosis': diagnosis,
                            'case_id': npz_file.stem,
                        })
        else:
            # Flat NPZ + external enriched reports.
            for npz_file in self.data_dir.glob("*.npz"):
                case_id = npz_file.stem
                report_json = self.reports_dir / f"{case_id}.json"

                if report_json.exists():
                    try:
                        with open(report_json) as f:
                            report_data = json.load(f)
                        diagnosis = report_data.get("diagnosis", "unknown") or "unknown"
                        diagnosis = normalize_diagnosis_name(diagnosis)
                    except Exception as e:
                        raise ValueError(f"Failed to read report for {case_id}: {e}") from e
                else:
                    raise ValueError(f"No enriched report assertion file for {case_id}: {report_json}")

                samples.append({
                    'path': str(npz_file),
                    'report_path': str(report_json),
                    'diagnosis': diagnosis,
                    'case_id': case_id,
                })
        
        return samples
    
    def _apply_split(self, split_ratio: Tuple[float, float, float], seed: int):
        """Apply train/val/test split."""
        np.random.seed(seed)
        indices = np.random.permutation(len(self.samples))
        
        n = len(self.samples)
        train_end = int(split_ratio[0] * n)
        val_end = int((split_ratio[0] + split_ratio[1]) * n)
        
        if self.split == 'train':
            selected_indices = indices[:train_end]
        elif self.split == 'val':
            selected_indices = indices[train_end:val_end]
        else:  # test
            selected_indices = indices[val_end:]
        
        self.samples = [self.samples[i] for i in selected_indices]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        model_input = _load_model_input(
            sample["path"],
            self.max_series_count,
            self.radiomics_normalization_path,
            self.radiomics_feature_buckets,
            self.radiomics_anatomy_buckets,
        )
        lung_window = model_input["lung_window"]
        mediastinum_window = model_input["mediastinum_window"]
        radiomics = model_input.get("radiomics")
        series_mask = model_input["series_mask"]

        lung_window, mediastinum_window = _apply_series_transform(
            self.transform,
            lung_window,
            mediastinum_window,
            model_input.get("patch_mask", series_mask),
            patch_collection="patch_mask" in model_input,
        )
        
        _, finding_labels, finding_loss_mask, assertion_codes = _load_report_assertion_targets(
            sample["report_path"],
            self.registry.finding_to_index,
        )
        
        # Get diagnosis label — prefer registry, fall back to legacy
        if self.registry is not None:
            diagnosis_label = self.registry.get_diagnosis_index(sample['diagnosis'])
        else:
            diagnosis_label = get_diagnosis_index(sample['diagnosis'])
        
        result = {
            'lung_window': torch.from_numpy(lung_window),  # (S, D, H, W)
            'mediastinum_window': torch.from_numpy(mediastinum_window),
            'series_mask': torch.from_numpy(series_mask),
            'finding_labels': torch.from_numpy(finding_labels),
            'finding_weights': torch.from_numpy(finding_loss_mask),
            'finding_loss_mask': torch.from_numpy(finding_loss_mask),
            'finding_assertion_codes': torch.from_numpy(assertion_codes),
            'diagnosis_label': torch.tensor(diagnosis_label, dtype=torch.long),
            'has_hard_labels': torch.tensor(True),
            'case_id': sample['case_id'],
        }
        if radiomics is not None:
            result["radiomics"] = torch.from_numpy(radiomics)
        if "patch_mask" in model_input:
            result.update({
                "patch_mask": torch.from_numpy(model_input["patch_mask"]),
                "patch_series_index": torch.from_numpy(
                    model_input["patch_series_index"]
                ),
                "patch_references": model_input["patch_references"],
                "case_manifest": model_input["case_manifest"],
                "radiomics_records": model_input["radiomics_records"],
                "radiomics_audit": model_input["radiomics_audit"],
                **{
                    key: torch.from_numpy(model_input[key])
                    for key in (
                        "radiomics_feature_ids",
                        "radiomics_anatomy_ids",
                        "radiomics_values",
                        "radiomics_availability",
                        "radiomics_quality",
                        "radiomics_mask",
                    )
                },
            })
        return result


class Tier2Dataset(Dataset):
    """
    Dataset for Tier 2 training (full labels with reports).
    
    Expected structure:
    data_dir/
    ├── preprocessed/
    │   ├── case_001.npz
    │   └── case_002.npz
    └── reports/
        ├── case_001.json
        └── case_002.json
    
    Report JSON files must follow the V2 structured-report schema and include
    findings-only ``finding_assertions``.
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        transform: Optional[Callable] = None,
        tokenizer = None,
        max_report_length: int = 512,
        registry: Optional['DataRegistry'] = None,
        split_ratio: Tuple[float, float, float] = (0.7, 0.15, 0.15),
        seed: int = 42,
        max_series_count: int = DEFAULT_MAX_SERIES_COUNT,
        expected_input_mode: Optional[str] = None,
        radiomics_normalization_path: Optional[str] = None,
        radiomics_feature_buckets: int = 8192,
        radiomics_anatomy_buckets: int = 512,
    ):
        """
        Initialize Tier 2 dataset.
        
        Args:
            data_dir: Path to data directory
            split: 'train', 'val', or 'test'
            transform: Optional data augmentation
            tokenizer: Tokenizer for reports
            max_report_length: Maximum report token length
            registry: DataRegistry instance (preferred)
            split_ratio: Train/val/test split ratios
            seed: Random seed
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_report_length = max_report_length
        self.registry = registry
        self.max_series_count = max_series_count
        self.expected_input_mode = expected_input_mode
        self.radiomics_normalization_path = radiomics_normalization_path
        self.radiomics_feature_buckets = radiomics_feature_buckets
        self.radiomics_anatomy_buckets = radiomics_anatomy_buckets

        self.preprocessed_dir = self.data_dir / "preprocessed"
        self.reports_dir = self.data_dir / "reports"
        
        if registry is None:
            raise ValueError("Tier2Dataset requires a DataRegistry for stable finding IDs")
        
        # Find samples
        self.samples = self._find_samples()
        self._apply_split(split_ratio, seed)
        
        logger.info(f"Tier2Dataset ({split}): {len(self.samples)} samples")
    
    def _find_samples(self) -> List[Dict]:
        """Find samples with both preprocessed data and reports."""
        samples = []
        packages = _discover_case_packages(self.preprocessed_dir)
        _validate_single_input_lineage(self.preprocessed_dir, packages)
        _enforce_input_mode(
            self.preprocessed_dir, packages, self.expected_input_mode
        )
        input_paths = packages or list(self.preprocessed_dir.glob("*.npz"))

        for input_path in input_paths:
            case_id = input_path.name if input_path.is_dir() else input_path.stem

            json_report = self.reports_dir / f"{case_id}.json"
            if json_report.exists():
                report_file = json_report
            else:
                raise ValueError(f"No enriched report assertion file for {case_id}: {json_report}")

            try:
                with open(report_file) as f:
                    report_data = json.load(f)
                validate_structured_report(report_data)
                findings_text, opinion_text = approved_report_text(report_data)
                diagnosis = report_data.get('diagnosis', 'unknown')

                samples.append({
                    'npz_path': str(input_path),
                    'report_path': str(report_file),
                    'case_id': case_id,
                    'diagnosis': normalize_diagnosis_name(diagnosis or 'unknown'),
                    'approved_findings_text': findings_text,
                    'approved_opinion_text': opinion_text,
                })
            except Exception as e:
                raise ValueError(f"Failed to load report for {case_id}: {e}") from e

        return samples
    
    def _apply_split(self, split_ratio: Tuple[float, float, float], seed: int):
        """Apply train/val/test split."""
        np.random.seed(seed)
        indices = np.random.permutation(len(self.samples))
        
        n = len(self.samples)
        train_end = int(split_ratio[0] * n)
        val_end = int((split_ratio[0] + split_ratio[1]) * n)
        
        if self.split == 'train':
            selected_indices = indices[:train_end]
        elif self.split == 'val':
            selected_indices = indices[train_end:val_end]
        else:
            selected_indices = indices[val_end:]
        
        self.samples = [self.samples[i] for i in selected_indices]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        model_input = _load_model_input(
            sample["npz_path"],
            self.max_series_count,
            self.radiomics_normalization_path,
            self.radiomics_feature_buckets,
            self.radiomics_anatomy_buckets,
        )
        lung_window = model_input["lung_window"]
        mediastinum_window = model_input["mediastinum_window"]
        radiomics = model_input.get("radiomics")
        series_mask = model_input["series_mask"]

        lung_window, mediastinum_window = _apply_series_transform(
            self.transform,
            lung_window,
            mediastinum_window,
            model_input.get("patch_mask", series_mask),
            patch_collection="patch_mask" in model_input,
        )
        
        _, finding_labels, finding_loss_mask, assertion_codes = _load_report_assertion_targets(
            sample["report_path"],
            self.registry.finding_to_index,
        )
        
        # Get diagnosis label — prefer registry, fall back to legacy
        if self.registry is not None:
            diagnosis_label = self.registry.get_diagnosis_index(sample['diagnosis'])
        else:
            diagnosis_label = get_diagnosis_index(sample['diagnosis'])
        
        approved_findings_ids, approved_findings_mask = _tokenize_report_text(
            self.tokenizer,
            sample["approved_findings_text"],
            self.max_report_length,
        )
        opinion_ids, opinion_mask = _tokenize_report_text(
            self.tokenizer,
            sample["approved_opinion_text"],
            self.max_report_length,
        )
        
        result = {
            'lung_window': torch.from_numpy(lung_window),
            'mediastinum_window': torch.from_numpy(mediastinum_window),
            'series_mask': torch.from_numpy(series_mask),
            'finding_labels': torch.from_numpy(finding_labels),
            'finding_weights': torch.from_numpy(finding_loss_mask),
            'finding_loss_mask': torch.from_numpy(finding_loss_mask),
            'finding_assertion_codes': torch.from_numpy(assertion_codes),
            'diagnosis_label': torch.tensor(diagnosis_label, dtype=torch.long),
            'has_hard_labels': torch.tensor(True),
            'approved_findings_ids': torch.from_numpy(approved_findings_ids),
            'approved_findings_mask': torch.from_numpy(approved_findings_mask),
            'opinion_ids': torch.from_numpy(opinion_ids),
            'opinion_mask': torch.from_numpy(opinion_mask),
            'case_id': sample['case_id'],
        }
        if radiomics is not None:
            result["radiomics"] = torch.from_numpy(radiomics)
        if "patch_mask" in model_input:
            result.update({
                "patch_mask": torch.from_numpy(model_input["patch_mask"]),
                "patch_series_index": torch.from_numpy(
                    model_input["patch_series_index"]
                ),
                "patch_references": model_input["patch_references"],
                "case_manifest": model_input["case_manifest"],
                "radiomics_records": model_input["radiomics_records"],
                "radiomics_audit": model_input["radiomics_audit"],
                **{
                    key: torch.from_numpy(model_input[key])
                    for key in (
                        "radiomics_feature_ids",
                        "radiomics_anatomy_ids",
                        "radiomics_values",
                        "radiomics_availability",
                        "radiomics_quality",
                        "radiomics_mask",
                    )
                },
            })
        return result


class CombinedDataset(Dataset):
    """
    Combined dataset that can use both Tier 1 and Tier 2 data.
    Useful for experiments mixing soft and hard labels.
    """
    
    def __init__(
        self,
        tier1_dataset: Optional[Tier1Dataset] = None,
        tier2_dataset: Optional[Tier2Dataset] = None,
        tier1_weight: float = 1.0,
        tier2_weight: float = 1.0,
    ):
        """
        Initialize combined dataset.
        
        Args:
            tier1_dataset: Optional Tier 1 dataset
            tier2_dataset: Optional Tier 2 dataset  
            tier1_weight: Sampling weight for Tier 1
            tier2_weight: Sampling weight for Tier 2
        """
        self.tier1_dataset = tier1_dataset
        self.tier2_dataset = tier2_dataset
        
        # Build index mapping
        self.index_map = []  # (dataset_idx, sample_idx)
        
        if tier1_dataset:
            for i in range(len(tier1_dataset)):
                self.index_map.append((0, i))
        
        if tier2_dataset:
            for i in range(len(tier2_dataset)):
                self.index_map.append((1, i))
        
        logger.info(f"CombinedDataset: {len(self.index_map)} total samples")
    
    def __len__(self) -> int:
        return len(self.index_map)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        dataset_idx, sample_idx = self.index_map[idx]
        
        if dataset_idx == 0:
            return self.tier1_dataset[sample_idx]
        else:
            return self.tier2_dataset[sample_idx]


def case_package_collate(batch: List[Dict]) -> Dict:
    """Pad variable patch/series counts without discarding valid evidence."""
    from torch.utils.data._utils.collate import default_collate

    if not batch or "patch_mask" not in batch[0]:
        return default_collate(batch)
    if any("patch_mask" not in item for item in batch):
        raise ValueError("Refusing to collate mixed legacy and case-package samples")

    batch_size = len(batch)
    max_patches = max(item["patch_mask"].shape[0] for item in batch)
    max_series = max(item["series_mask"].shape[0] for item in batch)
    patch_shape = batch[0]["lung_window"].shape[1:]
    max_tokens = max(item["radiomics_mask"].shape[-1] for item in batch)
    output = {
        "lung_window": torch.zeros((batch_size, max_patches, *patch_shape), dtype=torch.float32),
        "mediastinum_window": torch.zeros((batch_size, max_patches, *patch_shape), dtype=torch.float32),
        "patch_mask": torch.zeros((batch_size, max_patches), dtype=torch.float32),
        "patch_series_index": torch.full((batch_size, max_patches), -1, dtype=torch.long),
        "series_mask": torch.zeros((batch_size, max_series), dtype=torch.float32),
        "patch_references": [item["patch_references"] for item in batch],
        "case_manifest": [item["case_manifest"] for item in batch],
        "radiomics_records": [item["radiomics_records"] for item in batch],
        "radiomics_audit": [item["radiomics_audit"] for item in batch],
    }
    named_fields = {
        "radiomics_feature_ids": torch.long,
        "radiomics_anatomy_ids": torch.long,
        "radiomics_values": torch.float32,
        "radiomics_availability": torch.long,
        "radiomics_quality": torch.long,
        "radiomics_mask": torch.float32,
    }
    for key, dtype in named_fields.items():
        output[key] = torch.zeros(
            (batch_size, max_patches, max_tokens), dtype=dtype
        )
    variable_keys = set(output)
    for batch_index, item in enumerate(batch):
        patch_count = item["patch_mask"].shape[0]
        series_count = item["series_mask"].shape[0]
        output["lung_window"][batch_index, :patch_count] = item["lung_window"]
        output["mediastinum_window"][batch_index, :patch_count] = item["mediastinum_window"]
        token_count = item["radiomics_mask"].shape[-1]
        for key in named_fields:
            output[key][batch_index, :patch_count, :token_count] = item[key]
        output["patch_mask"][batch_index, :patch_count] = item["patch_mask"]
        output["patch_series_index"][batch_index, :patch_count] = item["patch_series_index"]
        output["series_mask"][batch_index, :series_count] = item["series_mask"]
    for key in batch[0]:
        if key not in variable_keys:
            output[key] = default_collate([item[key] for item in batch])
    return output


def create_data_loaders(
    config,
    tier: int,
    soft_label_generator: Optional[SoftLabelGenerator] = None,
    tokenizer = None,
    registry: Optional['DataRegistry'] = None,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train, validation, and test data loaders.
    
    Args:
        config: Configuration object
        tier: 1 or 2
        soft_label_generator: For Tier 1
        tokenizer: For Tier 2
        registry: DataRegistry instance (preferred)
        
    Returns:
        train_loader, val_loader, test_loader
    """
    from .augmentation import get_train_transforms, get_val_transforms
    
    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)
    
    if tier == 1:
        data_dir = config.tier1_data_dir
        DatasetClass = Tier1Dataset
        extra_kwargs = {
            'soft_label_generator': soft_label_generator,
            'registry': registry,
            'reports_dir': config.tier1_reports_dir,
            'max_series_count': int(getattr(config.data, 'max_series_count', DEFAULT_MAX_SERIES_COUNT)),
            'expected_input_mode': getattr(config.data, 'input_mode', None),
            'radiomics_normalization_path': config.data.radiomics_normalization_path,
            'radiomics_feature_buckets': config.data.radiomics_feature_buckets,
            'radiomics_anatomy_buckets': config.data.radiomics_anatomy_buckets,
        }
        batch_size = config.tier1.batch_size
    else:
        data_dir = config.tier2_data_dir
        DatasetClass = Tier2Dataset
        extra_kwargs = {
            'tokenizer': tokenizer,
            'max_report_length': config.model.max_report_length,
            'registry': registry,
            'max_series_count': int(getattr(config.data, 'max_series_count', DEFAULT_MAX_SERIES_COUNT)),
            'expected_input_mode': getattr(config.data, 'input_mode', None),
            'radiomics_normalization_path': config.data.radiomics_normalization_path,
            'radiomics_feature_buckets': config.data.radiomics_feature_buckets,
            'radiomics_anatomy_buckets': config.data.radiomics_anatomy_buckets,
        }
        batch_size = config.tier2.batch_size
    
    train_dataset = DatasetClass(
        data_dir=data_dir,
        split='train',
        transform=train_transform,
        **extra_kwargs,
    )
    
    val_dataset = DatasetClass(
        data_dir=data_dir,
        split='val',
        transform=val_transform,
        **extra_kwargs,
    )
    
    test_dataset = DatasetClass(
        data_dir=data_dir,
        split='test',
        transform=val_transform,
        **extra_kwargs,
    )
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.tier1.num_workers if tier == 1 else config.tier2.num_workers,
        pin_memory=config.tier1.pin_memory if tier == 1 else config.tier2.pin_memory,
        drop_last=True,
        collate_fn=case_package_collate,
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.tier1.num_workers if tier == 1 else config.tier2.num_workers,
        pin_memory=config.tier1.pin_memory if tier == 1 else config.tier2.pin_memory,
        collate_fn=case_package_collate,
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.tier1.num_workers if tier == 1 else config.tier2.num_workers,
        pin_memory=config.tier1.pin_memory if tier == 1 else config.tier2.pin_memory,
        collate_fn=case_package_collate,
    )
    
    return train_loader, val_loader, test_loader
