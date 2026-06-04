"""Dataset classes for Tier 1 and Tier 2 training."""

import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, Optional, List, Callable, Tuple, TYPE_CHECKING
import json
import logging

from knowledge_graph.soft_label_generator import SoftLabelGenerator, HardLabelExtractor
from knowledge_graph.diagnosis_finding_mappings import (
    normalize_diagnosis_name,
    get_diagnosis_index,
)

if TYPE_CHECKING:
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


def _apply_series_transform(transform, lung_series, mediastinum_series, series_mask):
    if transform is None:
        return lung_series, mediastinum_series
    lung_aug = lung_series.copy()
    mediastinum_aug = mediastinum_series.copy()
    for index in range(int(series_mask.sum())):
        lung_aug[index], mediastinum_aug[index] = transform(lung_aug[index], mediastinum_aug[index])
    return lung_aug, mediastinum_aug


class Tier1Dataset(Dataset):
    """
    Dataset for Tier 1 training (diagnosis-only labels).
    Uses knowledge graph for soft finding labels.
    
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
    ):
        """
        Initialize Tier 1 dataset.
        
        Args:
            data_dir: Path to preprocessed data directory
            split: 'train', 'val', or 'test'
            transform: Optional data augmentation transform
            soft_label_generator: Generator for soft finding labels
            registry: DataRegistry instance (preferred). If provided and soft_label_generator
                      is not given, creates a registry-aware SoftLabelGenerator.
            split_ratio: (train, val, test) split ratios
            seed: Random seed for splitting
            reports_dir: Optional path to reports directory. When set, diagnosis is
                         read from the corresponding <case_id>.json report file for
                         each NPZ in the flat preprocessed dir (small dataset mode).
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.registry = registry
        self.reports_dir = Path(reports_dir) if reports_dir else None
        self.max_series_count = max_series_count
        
        # Build soft label generator: use provided, or create from registry, or legacy
        if soft_label_generator is not None:
            self.soft_label_gen = soft_label_generator
        elif registry is not None:
            self.soft_label_gen = SoftLabelGenerator(registry=registry)
        else:
            self.soft_label_gen = SoftLabelGenerator()
        
        # Find all samples
        self.samples = self._find_samples()
        
        # Apply split
        self._apply_split(split_ratio, seed)
        
        logger.info(f"Tier1Dataset ({split}): {len(self.samples)} samples")
    
    def _find_samples(self) -> List[Dict]:
        """Find all preprocessed samples."""
        samples = []
        
        # Check for folder structure (diagnosis/case.npz)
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
                        samples.append({
                            'path': str(npz_file),
                            'diagnosis': diagnosis,
                            'case_id': npz_file.stem,
                        })

        elif self.reports_dir is not None:
            # Mode 3: Flat NPZ + external reports dir (small dataset mode).
            # Diagnosis is read from reports_dir/<case_id>.json.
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
                        logger.warning(f"Failed to read report for {case_id}: {e}")
                        diagnosis = "unknown"
                else:
                    logger.debug(f"No report JSON for {case_id}; skipping")
                    continue

                samples.append({
                    'path': str(npz_file),
                    'diagnosis': diagnosis,
                    'case_id': case_id,
                })

        else:
            # Mode 2: Flat structure — case.npz with embedded diagnosis metadata
            for npz_file in self.data_dir.glob("*.npz"):
                try:
                    # Try to load diagnosis from file
                    data = np.load(npz_file, allow_pickle=True)
                    if 'diagnosis' in data:
                        diagnosis = data['diagnosis'].item()
                        if isinstance(diagnosis, bytes):
                            diagnosis = diagnosis.decode('utf-8')
                        diagnosis = normalize_diagnosis_name(diagnosis)
                    else:
                        diagnosis = 'unknown'
                    
                    samples.append({
                        'path': str(npz_file),
                        'diagnosis': diagnosis,
                        'case_id': npz_file.stem,
                    })
                except Exception as e:
                    logger.warning(f"Failed to load {npz_file}: {e}")
        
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
        
        # Load patient-level preprocessed data. Legacy NPZs are promoted to
        # a one-series patient bundle for batching compatibility.
        data = np.load(sample['path'])
        lung_window, mediastinum_window, radiomics, series_mask = _load_patient_series_arrays(
            data,
            max_series_count=self.max_series_count,
        )

        lung_window, mediastinum_window = _apply_series_transform(
            self.transform,
            lung_window,
            mediastinum_window,
            series_mask,
        )
        
        # Generate soft labels from knowledge graph
        finding_labels, finding_weights = self.soft_label_gen.generate_soft_labels(
            sample['diagnosis']
        )
        
        # Get diagnosis label — prefer registry, fall back to legacy
        if self.registry is not None:
            diagnosis_label = self.registry.get_diagnosis_index(sample['diagnosis'])
        else:
            diagnosis_label = get_diagnosis_index(sample['diagnosis'])
        
        return {
            'lung_window': torch.from_numpy(lung_window),  # (S, D, H, W)
            'mediastinum_window': torch.from_numpy(mediastinum_window),
            'radiomics': torch.from_numpy(radiomics),  # (S, R)
            'series_mask': torch.from_numpy(series_mask),
            'finding_labels': torch.from_numpy(finding_labels),
            'finding_weights': torch.from_numpy(finding_weights),
            'diagnosis_label': torch.tensor(diagnosis_label, dtype=torch.long),
            'has_hard_labels': torch.tensor(False),
            'case_id': sample['case_id'],
        }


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
    
    Report JSON format:
    {
        "diagnosis": "lung_cancer",
        "findings": {
            "nodule": true,
            "mass": true,
            ...
        },
        "findings_text": "...",
        "opinion_text": "...",
        "full_report": "..."
    }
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

        self.preprocessed_dir = self.data_dir / "preprocessed"
        self.reports_dir = self.data_dir / "reports"
        
        self.hard_label_extractor = HardLabelExtractor(registry=registry)
        
        # Find samples
        self.samples = self._find_samples()
        self._apply_split(split_ratio, seed)
        
        logger.info(f"Tier2Dataset ({split}): {len(self.samples)} samples")
    
    def _find_samples(self) -> List[Dict]:
        """Find samples with both preprocessed data and reports."""
        samples = []

        for npz_file in self.preprocessed_dir.glob("*.npz"):
            case_id = npz_file.stem

            # Prefer already-converted .json; fall back to raw .txt
            json_report = self.reports_dir / f"{case_id}.json"
            txt_report = self.reports_dir / f"{case_id}.txt"

            if json_report.exists():
                report_file = json_report
                is_raw = False
            elif txt_report.exists():
                report_file = txt_report
                is_raw = True
            else:
                continue

            try:
                with open(report_file) as f:
                    report_data = json.load(f)

                if is_raw:
                    findings_text = report_data.get('findings', '')
                    opinion_text = report_data.get('opinion', '')
                    report_text = findings_text + "\n" + opinion_text
                    findings = {}
                    diagnosis = report_data.get('diagnosis', '') or ''
                else:
                    report_text = report_data.get('full_report', '') or report_data.get('findings_text', '')
                    findings = report_data.get('findings', {})
                    diagnosis = report_data.get('diagnosis', 'unknown')

                samples.append({
                    'npz_path': str(npz_file),
                    'report_path': str(report_file),
                    'case_id': case_id,
                    'diagnosis': normalize_diagnosis_name(diagnosis or 'unknown'),
                    'findings': findings,
                    'report_text': report_text,
                })
            except Exception as e:
                logger.warning(f"Failed to load report for {case_id}: {e}")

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
        
        # Load patient-level preprocessed data. Legacy NPZs are promoted to
        # a one-series patient bundle for batching compatibility.
        data = np.load(sample['npz_path'])
        lung_window, mediastinum_window, radiomics, series_mask = _load_patient_series_arrays(
            data,
            max_series_count=self.max_series_count,
        )

        lung_window, mediastinum_window = _apply_series_transform(
            self.transform,
            lung_window,
            mediastinum_window,
            series_mask,
        )
        
        # Extract hard labels from findings
        finding_labels = self.hard_label_extractor.extract_labels(sample['findings'])
        finding_weights = np.ones_like(finding_labels)  # Full confidence for hard labels
        
        # Get diagnosis label — prefer registry, fall back to legacy
        if self.registry is not None:
            diagnosis_label = self.registry.get_diagnosis_index(sample['diagnosis'])
        else:
            diagnosis_label = get_diagnosis_index(sample['diagnosis'])
        
        # Tokenize report
        if self.tokenizer:
            # Support both custom tokenizer and HuggingFace tokenizers
            if hasattr(self.tokenizer, '__call__'):
                # HuggingFace tokenizer
                encoding = self.tokenizer(
                    sample['report_text'],
                    max_length=self.max_report_length,
                    padding='max_length',
                    truncation=True,
                    return_tensors='np',
                )
                report_ids = encoding['input_ids'].squeeze(0)
                report_mask = encoding['attention_mask'].squeeze(0)
            else:
                # Custom tokenizer with encode method
                encoding = self.tokenizer.encode(
                    sample['report_text'],
                    max_length=self.max_report_length,
                )
                report_ids = encoding['input_ids']
                report_mask = encoding['attention_mask']
        else:
            report_ids = np.zeros(self.max_report_length, dtype=np.int64)
            report_mask = np.zeros(self.max_report_length, dtype=np.int64)
        
        return {
            'lung_window': torch.from_numpy(lung_window),
            'mediastinum_window': torch.from_numpy(mediastinum_window),
            'radiomics': torch.from_numpy(radiomics),
            'series_mask': torch.from_numpy(series_mask),
            'finding_labels': torch.from_numpy(finding_labels),
            'finding_weights': torch.from_numpy(finding_weights),
            'diagnosis_label': torch.tensor(diagnosis_label, dtype=torch.long),
            'has_hard_labels': torch.tensor(True),
            'report_ids': torch.from_numpy(report_ids),
            'report_mask': torch.from_numpy(report_mask),
            'case_id': sample['case_id'],
        }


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
            'max_series_count': int(getattr(config.data, 'max_series_count', DEFAULT_MAX_SERIES_COUNT)),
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
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.tier1.num_workers if tier == 1 else config.tier2.num_workers,
        pin_memory=config.tier1.pin_memory if tier == 1 else config.tier2.pin_memory,
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.tier1.num_workers if tier == 1 else config.tier2.num_workers,
        pin_memory=config.tier1.pin_memory if tier == 1 else config.tier2.pin_memory,
    )
    
    return train_loader, val_loader, test_loader
