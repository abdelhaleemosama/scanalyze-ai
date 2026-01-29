"""Tier 2 specific configuration overrides."""

from .base_config import BaseConfig


def get_tier2_config(**overrides) -> BaseConfig:
    """Get configuration optimized for Tier 2 training."""
    config = BaseConfig()
    
    # Tier 2 specific defaults - more conservative due to small dataset
    config.tier2.batch_size = 2
    config.tier2.epochs = 30
    config.tier2.learning_rate = 1e-5  # Lower LR for fine-tuning
    config.tier2.report_generator_lr = 1e-4
    config.tier2.weight_decay = 1e-4  # Higher regularization
    config.tier2.augment_prob = 0.7  # Heavier augmentation
    config.tier2.patience = 10  # Earlier stopping
    
    # Apply overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(config.tier2, key):
            setattr(config.tier2, key, value)
        elif hasattr(config.data, key):
            setattr(config.data, key, value)
        elif hasattr(config.model, key):
            setattr(config.model, key, value)
    
    return config


def get_tier2_kaggle_config(**overrides) -> BaseConfig:
    """Get Tier 2 configuration optimized for Kaggle."""
    config = get_tier2_config(**overrides)
    
    config.cloud_env = 'kaggle'
    config.tier2.batch_size = 1  # Very limited for report generation
    config.tier2.num_workers = 2
    config.mixed_precision = True
    
    # Kaggle paths
    config.output_dir = '/kaggle/working/output'
    config.checkpoint_dir = '/kaggle/working/checkpoints'
    config.log_dir = '/kaggle/working/logs'
    config.cache_dir = '/kaggle/working/cache'
    
    return config


def get_tier2_aws_config(**overrides) -> BaseConfig:
    """Get Tier 2 configuration optimized for AWS."""
    config = get_tier2_config(**overrides)
    
    config.cloud_env = 'aws'
    config.tier2.batch_size = 4
    config.tier2.num_workers = 8
    config.mixed_precision = True
    
    return config
