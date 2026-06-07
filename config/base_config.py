"""Base configuration class with all default parameters."""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path
import yaml
import os


@dataclass
class DataConfig:
    """Data-related configuration."""
    input_mode: str = "patch_case_package"

    # Input dimensions
    num_slices: int = 128
    slice_height: int = 256
    slice_width: int = 256
    
    # Windowing
    lung_window_center: float = -600.0
    lung_window_width: float = 1500.0
    mediastinum_window_center: float = 40.0
    mediastinum_window_width: float = 400.0
    
    # Spacing
    target_spacing: List[float] = field(default_factory=lambda: [1.5, 1.0, 1.0])
    
    # Legacy NPZ radiomics vector only
    radiomics_features_dim: int = 1500

    # Named radiomics
    radiomics_normalization_path: Optional[str] = None
    radiomics_feature_buckets: int = 8192
    radiomics_anatomy_buckets: int = 512

    # Legacy NPZ-only cap; never used by patch case packages.
    max_series_count: int = 4

    # Full-coverage physical patches
    patch_shape: List[int] = field(default_factory=lambda: [96, 160, 160])
    patch_overlap: List[int] = field(default_factory=lambda: [32, 48, 48])

    # Labels — Set dynamically from DataRegistry at runtime.
    # None means "will be populated from data + KG discovery".
    # Explicit int values can be provided to override (e.g. from YAML config).
    num_findings: Optional[int] = None
    num_diagnoses: Optional[int] = None


@dataclass
class ModelConfig:
    """Model architecture configuration."""
    # Feature Extractor
    backbone: str = "resnet50"
    initialization_mode: str = "verified_pretrained"
    pretrained_manifest_path: Optional[str] = None
    freeze_pretrained_backbone: bool = True
    unfreeze_layer4: bool = True
    unfreeze_earlier_layers: bool = False
    backbone_learning_rate_multiplier: float = 0.1
    patch_processing_group_size: int = 8
    cnn_feature_dim: int = 2048
    
    # Fusion
    radiomics_hidden_dim: int = 512
    radiomics_output_dim: int = 256
    radiomics_ablation_mode: str = "image_plus_radiomics"
    fused_feature_dim: int = 512
    
    # Finding Classifier
    finding_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    finding_dropout: float = 0.3
    
    # Diagnosis Reasoner
    diagnosis_hidden_dims: List[int] = field(default_factory=lambda: [256, 128])
    diagnosis_dropout: float = 0.3
    
    # Report Generator
    findings_encoder_layers: int = 3
    decoder_layers: int = 6
    decoder_heads: int = 8
    decoder_dim: int = 512
    decoder_ff_dim: int = 2048
    decoder_dropout: float = 0.1
    max_report_length: int = 512
    vocab_size: int = 30522  # BERT/BioClinicalBERT vocab size
    pad_token_id: int = 0
    bos_token_id: int = 101
    eos_token_id: int = 102

    # Required finding visualization
    visualization_seed_threshold: float = 0.7
    visualization_continuation_threshold: float = 0.35
    visualization_min_region_voxels: int = 8
    visualization_cleanup_days: int = 30


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    # General
    seed: int = 42
    num_workers: int = 4
    pin_memory: bool = True
    
    # Optimization
    optimizer: str = "adamw"
    weight_decay: float = 1e-5
    gradient_clip: float = 5.0  # Increased from 1.0 for stability with large losses
    
    # Learning rate scheduling
    scheduler: str = "cosine"
    warmup_epochs: int = 5
    min_lr: float = 1e-7
    
    # Early stopping
    patience: int = 20  # Increased from 10 for small dataset with noisy validation
    min_delta: float = 0.01  # Increased from 1e-4 to require meaningful improvement
    
    # Checkpointing
    save_every: int = 5
    keep_last_n: int = 3


@dataclass
class Tier1TrainingConfig(TrainingConfig):
    """Tier 1 specific training config."""
    batch_size: int = 6  # Reverted from 2 - works better with current LR
    epochs: int = 50
    learning_rate: float = 1e-6  # Further reduced from 5e-6 for numerical stability
    
    # Loss weights
    finding_loss_weight: float = 0.5  # Reduced from 1.0 to prevent finding loss dominance
    diagnosis_loss_weight: float = 1.0
    
    # Augmentation
    augment_prob: float = 0.5
    rotation_range: float = 15.0
    scale_range: List[float] = field(default_factory=lambda: [0.9, 1.1])
    intensity_shift_range: float = 0.1


@dataclass
class Tier2TrainingConfig(TrainingConfig):
    """Tier 2 specific training config."""
    batch_size: int = 2
    epochs: int = 30
    learning_rate: float = 1e-5
    report_generator_lr: float = 1e-4
    
    # Loss weights
    finding_loss_weight: float = 1.0
    diagnosis_loss_weight: float = 1.0
    report_loss_weight: float = 1.0
    soft_label_weight: float = 0.2
    hard_label_weight: float = 0.8

    # Findings-only ranked opinions
    opinion_candidate_count: int = 8
    opinion_diversity_penalty: float = 0.3
    opinion_min_candidates: int = 2
    opinion_max_candidates: int = 4
    opinion_duplicate_similarity: float = 0.8
    opinion_present_threshold: float = 0.5
    opinion_uncertain_threshold: float = 0.35
    opinion_scheduled_sampling_start_epoch: int = 3
    opinion_scheduled_sampling_full_epoch: int = 20
    opinion_scheduled_sampling_max_probability: float = 1.0
    opinion_calibration_temperature: float = 1.0
    opinion_calibration_bias: float = 0.0
    
    # Layer freezing
    freeze_layers: List[str] = field(default_factory=lambda: ['layer1', 'layer2', 'layer3'])
    
    # Augmentation (heavier)
    augment_prob: float = 0.7
    rotation_range: float = 20.0
    scale_range: List[float] = field(default_factory=lambda: [0.85, 1.15])
    intensity_shift_range: float = 0.15


@dataclass
class BaseConfig:
    """Complete configuration."""
    # Sub-configs
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    tier1: Tier1TrainingConfig = field(default_factory=Tier1TrainingConfig)
    tier2: Tier2TrainingConfig = field(default_factory=Tier2TrainingConfig)
    
    # Paths
    tier1_data_dir: Optional[str] = None
    tier1_reports_dir: Optional[str] = None
    tier2_data_dir: Optional[str] = None
    output_dir: str = "./output"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    cache_dir: str = "./cache"
    
    # Execution
    device: str = "auto"  # 'auto', 'cuda', 'cpu', 'mps'
    mixed_precision: bool = True
    compile_model: bool = False  # PyTorch 2.0 compile
    
    # Logging
    log_level: str = "INFO"
    use_wandb: bool = False
    wandb_project: str = "ct-scan-analysis"
    wandb_entity: Optional[str] = None
    
    # Cloud environment
    cloud_env: Optional[str] = None  # 'kaggle', 'aws', 'gcp', None
    
    # Small dataset mode: use Tier 2 data for Tier 1 pretraining too
    # Automatically set when only one data directory is provided
    small_dataset_mode: bool = False
    
    def __post_init__(self):
        """Create directories and resolve paths."""
        for dir_attr in ['output_dir', 'checkpoint_dir', 'log_dir', 'cache_dir']:
            path = Path(getattr(self, dir_attr))
            path.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'BaseConfig':
        """Load configuration from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'BaseConfig':
        """Create config from dictionary."""
        config = cls()
        
        # Update nested configs
        if 'data' in config_dict:
            for k, v in config_dict['data'].items():
                setattr(config.data, k, v)
        if 'model' in config_dict:
            for k, v in config_dict['model'].items():
                setattr(config.model, k, v)
        if 'tier1' in config_dict:
            for k, v in config_dict['tier1'].items():
                setattr(config.tier1, k, v)
        if 'tier2' in config_dict:
            for k, v in config_dict['tier2'].items():
                setattr(config.tier2, k, v)
        
        # Update top-level attrs
        for k, v in config_dict.items():
            if k not in ['data', 'model', 'tier1', 'tier2'] and hasattr(config, k):
                setattr(config, k, v)
        
        config.__post_init__()
        return config
    
    def to_yaml(self, yaml_path: str):
        """Save configuration to YAML file."""
        config_dict = self.to_dict()
        with open(yaml_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'data': self.data.__dict__.copy(),
            'model': self.model.__dict__.copy(),
            'tier1': self.tier1.__dict__.copy(),
            'tier2': self.tier2.__dict__.copy(),
            'tier1_data_dir': self.tier1_data_dir,
            'tier1_reports_dir': self.tier1_reports_dir,
            'tier2_data_dir': self.tier2_data_dir,
            'output_dir': self.output_dir,
            'checkpoint_dir': self.checkpoint_dir,
            'log_dir': self.log_dir,
            'cache_dir': self.cache_dir,
            'device': self.device,
            'mixed_precision': self.mixed_precision,
            'compile_model': self.compile_model,
            'log_level': self.log_level,
            'use_wandb': self.use_wandb,
            'wandb_project': self.wandb_project,
            'wandb_entity': self.wandb_entity,
            'cloud_env': self.cloud_env,
            'small_dataset_mode': self.small_dataset_mode,
        }
    
    def get_device(self) -> str:
        """Get the appropriate device."""
        import torch
        if self.device == 'auto':
            if torch.cuda.is_available():
                return 'cuda'
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                return 'mps'
            return 'cpu'
        return self.device
