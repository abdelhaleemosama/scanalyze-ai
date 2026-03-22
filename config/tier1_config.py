"""Tier 1 specific configuration overrides."""

from .base_config import BaseConfig


def get_tier1_config(**overrides) -> BaseConfig:
    """Get configuration optimized for Tier 1 training."""
    config = BaseConfig()
    
    # Tier 1 specific defaults
    config.tier1.batch_size = 4
    config.tier1.epochs = 50
    config.tier1.learning_rate = 1e-4
    config.tier1.weight_decay = 1e-5
    config.tier1.augment_prob = 0.5
    
    # Apply overrides
    for key, value in overrides.items():
        if hasattr(config, key):
            setattr(config, key, value)
        elif hasattr(config.tier1, key):
            setattr(config.tier1, key, value)
        elif hasattr(config.data, key):
            setattr(config.data, key, value)
        elif hasattr(config.model, key):
            setattr(config.model, key, value)
    
    return config


def get_tier1_kaggle_config(**overrides) -> BaseConfig:
    """
    Get Tier 1 configuration optimized for Kaggle dual T4 (2×16GB VRAM).

    Uses DataParallel across both GPUs. With dual T4s:
      - batch_size=8 fits comfortably (4 per GPU with 128×256×256 volumes)
      - mixed_precision=True halves memory, allows larger batches
      - num_workers=4 (Kaggle gives 4 CPU cores)
      - gradient_accumulation can be used to simulate larger batches
    """
    config = get_tier1_config(**overrides)

    config.cloud_env = 'kaggle'
    config.mixed_precision = True
    config.compile_model = False  # torch.compile unstable on T4 + older CUDA

    # Dual T4: effective batch = 8 across both GPUs
    config.tier1.batch_size = 8
    config.tier1.num_workers = 4
    config.tier1.pin_memory = True

    # Kaggle paths
    config.output_dir = '/kaggle/working/output'
    config.checkpoint_dir = '/kaggle/working/output/checkpoints'
    config.log_dir = '/kaggle/working/output/logs'
    config.cache_dir = '/kaggle/working/output/cache'

    # Apply caller overrides last
    for key, value in overrides.items():
        for obj in [config, config.tier1, config.data, config.model]:
            if hasattr(obj, key):
                setattr(obj, key, value)
                break

    return config


def get_tier1_aws_config(**overrides) -> BaseConfig:
    """Get Tier 1 configuration optimized for AWS."""
    config = get_tier1_config(**overrides)
    
    # AWS-specific adjustments
    config.cloud_env = 'aws'
    config.tier1.batch_size = 8  # Larger instances available
    config.tier1.num_workers = 8
    config.mixed_precision = True
    config.compile_model = True  # Use torch.compile on AWS
    
    return config
