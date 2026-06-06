"""
Training module for Tier 1 and Tier 2 training.

NEW: Optimized trainers with all 11 improvements:
1. Mixed Precision (AMP) - 2x faster, 2x less memory
2. Learning Rate Schedulers with Warmup
3. Gradient Accumulation - simulate larger batch sizes
4. torch.compile() - 10-30% speedup
5. Data Loading Optimizations
6. Model EMA - better generalization
7. Configurable parameters (no hardcoding)
8. Input Validation & NaN Handling
9. WandB/TensorBoard Logging
10. Adaptive Curriculum Learning - dynamic Tier1/Tier2 mix
11. Better Checkpointing - full state for perfect resume
"""

from .losses import SoftBCEWithWeights, MaskedAssertionBCE, HybridFindingLoss, CombinedLoss
from .trainer import Trainer
from .tier1_trainer import Tier1Trainer
from .tier2_trainer import Tier2Trainer, create_tier2_trainer

# New optimized trainers
from .trainer_optimized import (
    OptimizedTrainer,
    ModelEMA,
    NaNDetector,
    ExperimentLogger,
    AdaptiveCurriculum,
    get_cosine_schedule_with_warmup,
    compile_model,
)
from .tier1_trainer_optimized import (
    OptimizedTier1Trainer,
    create_optimized_tier1_trainer,
)

__all__ = [
    # Original trainers
    'SoftBCEWithWeights',
    'MaskedAssertionBCE',
    'HybridFindingLoss',
    'CombinedLoss',
    'Trainer',
    'Tier1Trainer',
    'Tier2Trainer',
    'create_tier2_trainer',
    # Optimized trainers
    'OptimizedTrainer',
    'OptimizedTier1Trainer',
    'create_optimized_tier1_trainer',
    # Training utilities
    'ModelEMA',
    'NaNDetector',
    'ExperimentLogger',
    'AdaptiveCurriculum',
    'get_cosine_schedule_with_warmup',
    'compile_model',
]
