"""
Optimized base trainer class with all 11 improvements.

Improvements:
1. Mixed Precision Training (AMP)
2. Learning Rate Schedulers with Warmup
3. Gradient Accumulation
4. torch.compile() Support
5. Data Loading Optimizations (handled in dataloader creation)
6. Model EMA (Exponential Moving Average)
7. Configurable parameters (no hardcoded values)
8. Input Validation & NaN Handling
9. WandB/TensorBoard Logging
10. Adaptive Curriculum Learning (Tier1 specific)
11. Better Checkpointing (full state)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from typing import Dict, Optional, Callable, Any, List
import logging
from tqdm import tqdm
import json
import time
import math
import copy

logger = logging.getLogger(__name__)


# ============================================================================
# OPTIMIZATION 6: Model EMA
# ============================================================================

class ModelEMA:
    """
    Exponential Moving Average of model weights.
    
    Benefits:
    - Smoother weights = better generalization
    - 0.5-1% better test accuracy typically
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.999, device: str = None):
        self.decay = decay
        self.device = device
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
                if device:
                    self.shadow[name] = self.shadow[name].to(device)
    
    def update(self, model: nn.Module):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if param.requires_grad and name in self.shadow:
                    self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)
    
    def apply_shadow(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])
    
    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup = {}
    
    def state_dict(self) -> Dict:
        return {'shadow': {k: v.cpu() for k, v in self.shadow.items()}, 'decay': self.decay}
    
    def load_state_dict(self, state_dict: Dict):
        self.decay = state_dict.get('decay', self.decay)
        for name, param in state_dict.get('shadow', {}).items():
            if name in self.shadow:
                self.shadow[name].copy_(param)


# ============================================================================
# OPTIMIZATION 8: NaN Detection
# ============================================================================

class NaNDetector:
    """Detects NaN/Inf values in tensors and gradients."""
    
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.nan_count = 0
        self.inf_count = 0
    
    def check_tensor(self, tensor: torch.Tensor, name: str = "tensor") -> bool:
        if not self.enabled:
            return True
        
        has_nan = torch.isnan(tensor).any().item()
        has_inf = torch.isinf(tensor).any().item()
        
        if has_nan:
            self.nan_count += 1
            logger.warning(f"NaN detected in {name}! Count: {self.nan_count}")
            return False
        
        if has_inf:
            self.inf_count += 1
            logger.warning(f"Inf detected in {name}! Count: {self.inf_count}")
            return False
        
        return True
    
    def check_gradients(self, model: nn.Module, name: str = "model") -> bool:
        if not self.enabled:
            return True
        
        for param_name, param in model.named_parameters():
            if param.grad is not None:
                if not self.check_tensor(param.grad, f"{name}.{param_name}.grad"):
                    return False
        return True


# ============================================================================
# OPTIMIZATION 9: Experiment Logger
# ============================================================================

class ExperimentLogger:
    """Unified experiment logger for WandB and TensorBoard."""
    
    def __init__(
        self,
        project_name: str = "tier1-training",
        run_name: str = None,
        config: Dict = None,
        log_dir: str = None,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
    ):
        self.wandb_run = None
        self.tb_writer = None
        self.step = 0
        
        if use_wandb:
            try:
                import wandb
                self.wandb_run = wandb.init(project=project_name, name=run_name, config=config, reinit=True)
                logger.info(f"WandB initialized: {project_name}/{run_name}")
            except (ImportError, Exception) as e:
                logger.warning(f"WandB not available: {e}")
        
        if self.wandb_run is None and use_tensorboard and log_dir:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=log_dir)
                logger.info(f"TensorBoard initialized: {log_dir}")
            except ImportError:
                logger.warning("TensorBoard not available")
    
    def log(self, metrics: Dict[str, Any], step: int = None):
        if step is None:
            step = self.step
            self.step += 1
        
        if self.wandb_run is not None:
            import wandb
            wandb.log(metrics, step=step)
        
        if self.tb_writer is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    self.tb_writer.add_scalar(key, value, step)
    
    def finish(self):
        if self.wandb_run is not None:
            import wandb
            wandb.finish()
        if self.tb_writer is not None:
            self.tb_writer.close()


# ============================================================================
# OPTIMIZATION 2: Learning Rate Schedulers
# ============================================================================

def get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps, num_cycles=0.5, last_epoch=-1):
    """Cosine LR schedule with warmup."""
    def lr_lambda(current_step):
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        progress = float(current_step - num_warmup_steps) / float(max(1, num_training_steps - num_warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * num_cycles * 2.0 * progress)))
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch)


# ============================================================================
# OPTIMIZATION 10: Adaptive Curriculum Learning
# ============================================================================

class AdaptiveCurriculum:
    """
    Adaptive Curriculum Learning for Two-Tier Training.
    
    Dynamically adjusts the mix of Tier 1 (diagnosis-only) and Tier 2 (full label)
    training based on validation performance.
    
    Strategy:
    - Start with mostly Tier 1 (easier, more data)
    - Gradually increase Tier 2 ratio as model improves
    - If validation loss increases, temporarily increase Tier 1 ratio
    """
    
    def __init__(
        self,
        initial_tier1_ratio: float = 0.8,  # Start with 80% Tier 1
        min_tier1_ratio: float = 0.2,      # At least 20% Tier 1
        max_tier1_ratio: float = 0.9,      # At most 90% Tier 1
        improvement_threshold: float = 0.01,  # 1% improvement to increase Tier 2
        patience: int = 3,                  # Steps without improvement before rollback
        adjustment_rate: float = 0.05,      # 5% adjustment per step
    ):
        self.tier1_ratio = initial_tier1_ratio
        self.min_ratio = min_tier1_ratio
        self.max_ratio = max_tier1_ratio
        self.improvement_threshold = improvement_threshold
        self.patience = patience
        self.adjustment_rate = adjustment_rate
        
        self.best_val_loss = float('inf')
        self.no_improvement_count = 0
        self.history = []
    
    def step(self, val_loss: float) -> float:
        """
        Update curriculum based on validation loss.
        
        Args:
            val_loss: Current validation loss
            
        Returns:
            New Tier 1 ratio
        """
        improvement = (self.best_val_loss - val_loss) / max(self.best_val_loss, 1e-8)
        
        self.history.append({
            'val_loss': val_loss,
            'tier1_ratio': self.tier1_ratio,
            'improvement': improvement,
        })
        
        if val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            
            # If significant improvement, increase Tier 2 ratio
            if improvement > self.improvement_threshold:
                self.no_improvement_count = 0
                self.tier1_ratio = max(
                    self.min_ratio,
                    self.tier1_ratio - self.adjustment_rate
                )
                logger.info(
                    f"Curriculum: Improvement {improvement:.4f}, "
                    f"increasing Tier 2 (Tier 1 ratio: {self.tier1_ratio:.2f})"
                )
        else:
            self.no_improvement_count += 1
            
            # If stagnating, increase Tier 1 ratio (easier learning)
            if self.no_improvement_count >= self.patience:
                self.tier1_ratio = min(
                    self.max_ratio,
                    self.tier1_ratio + self.adjustment_rate
                )
                self.no_improvement_count = 0
                logger.info(
                    f"Curriculum: No improvement for {self.patience} steps, "
                    f"increasing Tier 1 (Tier 1 ratio: {self.tier1_ratio:.2f})"
                )
        
        return self.tier1_ratio
    
    def get_batch_split(self, batch_size: int) -> tuple:
        """
        Get number of Tier 1 and Tier 2 samples for a batch.
        
        Args:
            batch_size: Total batch size
            
        Returns:
            (tier1_samples, tier2_samples)
        """
        tier1_samples = int(batch_size * self.tier1_ratio)
        tier2_samples = batch_size - tier1_samples
        return tier1_samples, tier2_samples
    
    def state_dict(self) -> Dict:
        return {
            'tier1_ratio': self.tier1_ratio,
            'best_val_loss': self.best_val_loss,
            'no_improvement_count': self.no_improvement_count,
            'history': self.history,
        }
    
    def load_state_dict(self, state_dict: Dict):
        self.tier1_ratio = state_dict['tier1_ratio']
        self.best_val_loss = state_dict['best_val_loss']
        self.no_improvement_count = state_dict['no_improvement_count']
        self.history = state_dict['history']


# ============================================================================
# OPTIMIZATION 4: torch.compile
# ============================================================================

def compile_model(model: nn.Module, enabled: bool = True, mode: str = "default") -> nn.Module:
    """Compile model with torch.compile for 10-30% speedup."""
    if not enabled:
        return model
    
    if not hasattr(torch, 'compile'):
        logger.warning("torch.compile requires PyTorch 2.0+. Skipping.")
        return model
    
    try:
        compiled = torch.compile(model, mode=mode)
        logger.info(f"Model compiled with torch.compile (mode={mode})")
        return compiled
    except Exception as e:
        logger.warning(f"torch.compile failed: {e}. Using uncompiled model.")
        return model


# ============================================================================
# MAIN OPTIMIZED TRAINER
# ============================================================================

class OptimizedTrainer:
    """
    Optimized base trainer with all improvements.
    """
    
    def __init__(
        self,
        config,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        # Optimization configs
        mixed_precision: bool = True,
        gradient_accumulation_steps: int = 1,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        nan_detection: bool = True,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        compile_model_flag: bool = False,
    ):
        self.config = config
        self.device = device
        
        # OPTIMIZATION 4: torch.compile
        if compile_model_flag:
            model = compile_model(model, enabled=True)
        
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        
        # OPTIMIZATION 1: Mixed Precision
        self.mixed_precision = mixed_precision and device == 'cuda'
        self.scaler = GradScaler() if self.mixed_precision else None
        logger.info(f"Mixed precision: {self.mixed_precision}")
        
        # OPTIMIZATION 3: Gradient Accumulation
        self.gradient_accumulation_steps = gradient_accumulation_steps
        logger.info(f"Gradient accumulation: {gradient_accumulation_steps}x")
        
        # OPTIMIZATION 6: Model EMA
        self.use_ema = use_ema
        self.ema = ModelEMA(model, decay=ema_decay, device=device) if use_ema else None
        logger.info(f"Model EMA: {use_ema} (decay={ema_decay})")
        
        # OPTIMIZATION 8: NaN Detection
        self.nan_detector = NaNDetector(enabled=nan_detection)
        
        # OPTIMIZATION 9: Experiment Logging
        checkpoint_dir = Path(config.checkpoint_dir) if hasattr(config, 'checkpoint_dir') else Path('./checkpoints')
        self.exp_logger = ExperimentLogger(
            project_name="tier1-training",
            log_dir=str(checkpoint_dir / "tensorboard"),
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
            config=config.to_dict() if hasattr(config, 'to_dict') else {},
        )
        
        # Checkpointing
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Tracking
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.history = {'train_loss': [], 'val_loss': [], 'metrics': []}
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        loss_fn: Callable,
    ) -> Dict[str, float]:
        """Train for one epoch with all optimizations."""
        self.model.train()
        epoch_losses = {}
        num_batches = len(train_loader)
        
        self.optimizer.zero_grad()
        
        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            batch = self._move_to_device(batch)
            if batch_idx == 0:
                patch_mask = batch.get("patch_mask")
                logger.info(
                    "First training batch ready: cases=%s, valid_patches=%s",
                    batch.get("case_id", "<unknown>"),
                    int(patch_mask.sum().item()) if patch_mask is not None else "legacy",
                )
            
            # OPTIMIZATION 1+3: AMP + Gradient Accumulation
            if self.mixed_precision:
                with autocast():
                    losses = self._compute_loss(batch, loss_fn)
                    scaled_loss = losses['total_loss'] / self.gradient_accumulation_steps
                
                self.scaler.scale(scaled_loss).backward()
            else:
                losses = self._compute_loss(batch, loss_fn)
                scaled_loss = losses['total_loss'] / self.gradient_accumulation_steps
                scaled_loss.backward()
            
            # OPTIMIZATION 8: NaN check
            if not self.nan_detector.check_tensor(losses['total_loss'], "loss"):
                logger.error(f"NaN loss at batch {batch_idx}! Skipping update.")
                self.optimizer.zero_grad()
                continue
            
            # Update weights (considering accumulation)
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == num_batches:
                # Get gradient clip value - try tier1/tier2 config first, then top-level
                gradient_clip = 1.0  # default
                if hasattr(self.config, 'tier1') and hasattr(self.config.tier1, 'gradient_clip'):
                    gradient_clip = self.config.tier1.gradient_clip
                elif hasattr(self.config, 'tier2') and hasattr(self.config.tier2, 'gradient_clip'):
                    gradient_clip = self.config.tier2.gradient_clip
                elif hasattr(self.config, 'gradient_clip'):
                    gradient_clip = self.config.gradient_clip
                
                if self.mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                    
                    # OPTIMIZATION 8: Gradient NaN check
                    if not self.nan_detector.check_gradients(self.model):
                        logger.error(f"NaN gradients at batch {batch_idx}! Skipping update.")
                        self.optimizer.zero_grad(set_to_none=True)
                        self.scaler.update()
                        continue

                    # Gradient clipping
                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                    
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # OPTIMIZATION 2: LR scheduling per step
                if self.scheduler and hasattr(self.scheduler, 'step') and not hasattr(self.scheduler, 'step_batch'):
                    # Check if it's a per-step scheduler (like cosine warmup)
                    pass  # Will step at end of epoch for ReduceLROnPlateau
                
                # OPTIMIZATION 6: Update EMA
                if self.ema:
                    self.ema.update(self.model)
                
                self.global_step += 1
            
            # Track losses
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()
            
            pbar.set_postfix({
                k: f"{v / (batch_idx + 1):.4f}" for k, v in epoch_losses.items()
            })
        
        epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        
        return epoch_losses
    
    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
        loss_fn: Callable,
        use_ema: bool = True,
    ) -> Dict[str, float]:
        """Validate with optional EMA weights."""
        # OPTIMIZATION 6: Use EMA for validation
        if use_ema and self.ema:
            self.ema.apply_shadow(self.model)
        
        self.model.eval()
        epoch_losses = {}
        num_batches = len(val_loader)
        
        all_preds = []
        all_labels = []
        
        for batch in tqdm(val_loader, desc="Validation"):
            batch = self._move_to_device(batch)
            
            if self.mixed_precision:
                with autocast():
                    losses = self._compute_loss(batch, loss_fn)
                    preds = self._get_predictions(batch)
            else:
                losses = self._compute_loss(batch, loss_fn)
                preds = self._get_predictions(batch)
            
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()
            
            if preds is not None:
                all_preds.append(preds)
                # For Tier 1, use diagnosis_label; for Tier 2, use finding_labels
                label_key = 'diagnosis_label' if 'diagnosis_label' in batch else 'finding_labels'
                all_labels.append(batch[label_key])
        
        # Restore training weights
        if use_ema and self.ema:
            self.ema.restore(self.model)
        
        epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        
        metrics = self._compute_metrics(all_preds, all_labels)
        epoch_losses.update(metrics)
        
        return epoch_losses
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: Callable,
        epochs: int,
        patience: int = 10,
    ) -> Dict[str, list]:
        """Full training loop with all optimizations."""
        logger.info(f"Starting OPTIMIZED training for {epochs} epochs")
        start_time = time.time()
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            train_losses = self.train_epoch(train_loader, loss_fn)
            val_losses = self.validate(val_loader, loss_fn)
            
            # Update scheduler
            if self.scheduler:
                if hasattr(self.scheduler, 'step'):
                    self.scheduler.step(val_losses['total_loss'])
            
            # OPTIMIZATION 9: Log to WandB/TensorBoard
            self.exp_logger.log({
                'train_loss': train_losses['total_loss'],
                'val_loss': val_losses['total_loss'],
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'epoch': epoch + 1,
            }, step=self.global_step)
            
            self._log_epoch(train_losses, val_losses)
            
            self.history['train_loss'].append(train_losses['total_loss'])
            self.history['val_loss'].append(val_losses['total_loss'])
            self.history['metrics'].append(val_losses)
            
            # Checkpointing
            is_best = val_losses['total_loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_losses['total_loss']
                self.patience_counter = 0
                self.save_checkpoint('best.pth', is_best=True)
            else:
                self.patience_counter += 1
            
            if hasattr(self.config, 'tier1') and (epoch + 1) % self.config.tier1.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}.pth')
            
            if self.patience_counter >= patience:
                logger.info(f"Early stopping at epoch {epoch + 1}")
                break
        
        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed / 60:.2f} minutes")
        
        self.save_checkpoint('final.pth')
        self.exp_logger.finish()
        
        return self.history
    
    def _move_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    
    def _compute_loss(self, batch: Dict[str, torch.Tensor], loss_fn: Callable) -> Dict[str, torch.Tensor]:
        raise NotImplementedError
    
    def _get_predictions(self, batch: Dict[str, torch.Tensor]) -> Optional[torch.Tensor]:
        return None
    
    def _compute_metrics(self, all_preds: list, all_labels: list) -> Dict[str, float]:
        return {}
    
    def _log_epoch(self, train_losses: Dict[str, float], val_losses: Dict[str, float]):
        lr = self.optimizer.param_groups[0]['lr']
        logger.info(
            f"Epoch {self.current_epoch + 1}: "
            f"Train Loss: {train_losses['total_loss']:.4f}, "
            f"Val Loss: {val_losses['total_loss']:.4f}, "
            f"LR: {lr:.2e}"
        )
    
    # OPTIMIZATION 11: Full checkpoint saving
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save complete checkpoint with all state."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else {},
            # RNG states for reproducibility
            'rng_state': {
                'torch': torch.random.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        if self.ema:
            checkpoint['ema_state_dict'] = self.ema.state_dict()
        
        # Save DataRegistry state if available
        if hasattr(self, 'registry') and self.registry is not None:
            checkpoint['registry_state'] = self.registry.to_dict()
        
        # Save numpy RNG
        try:
            import numpy as np
            checkpoint['rng_state']['numpy'] = np.random.get_state()
        except ImportError:
            pass
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Saved FULL checkpoint: {path}")
        
        if is_best:
            logger.info(f"New best model (val_loss: {self.best_val_loss:.4f})")
    
    def load_checkpoint(self, path: str, load_optimizer: bool = True, restore_rng: bool = True):
        """Load complete checkpoint, expanding heads if registry grew."""
        from utils.checkpoint import expand_checkpoint_heads
        from knowledge_graph.data_registry import DataRegistry

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        old_registry = None
        if 'registry_state' in checkpoint:
            old_registry = DataRegistry.from_dict(checkpoint['registry_state'])
        if old_registry and hasattr(self, 'registry') and self.registry is not None:
            old_f, old_d = old_registry.num_findings, old_registry.num_diagnoses
            new_f, new_d = self.registry.num_findings, self.registry.num_diagnoses
            if new_f != old_f or new_d != old_d:
                checkpoint = expand_checkpoint_heads(checkpoint, old_f, old_d, new_f, new_d)
                load_optimizer = False
                logger.info("Optimizer state skipped — head dimensions changed")

        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        if self.ema and 'ema_state_dict' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.history = checkpoint.get('history', {'train_loss': [], 'val_loss': [], 'metrics': []})
        
        # Restore RNG states
        if restore_rng and 'rng_state' in checkpoint:
            rng_state = checkpoint['rng_state']
            if rng_state.get('torch') is not None:
                try:
                    torch.random.set_rng_state(rng_state['torch'])
                except (TypeError, RuntimeError, ValueError) as exc:
                    logger.warning("Skipping incompatible torch RNG state from checkpoint: %s", exc)
            if rng_state.get('cuda') is not None and torch.cuda.is_available():
                try:
                    torch.cuda.set_rng_state_all(rng_state['cuda'])
                except (TypeError, RuntimeError, ValueError) as exc:
                    logger.warning("Skipping incompatible CUDA RNG state from checkpoint: %s", exc)
            if rng_state.get('numpy') is not None:
                try:
                    import numpy as np
                    np.random.set_state(rng_state['numpy'])
                except (ImportError, TypeError, RuntimeError, ValueError) as exc:
                    logger.warning("Skipping incompatible NumPy RNG state from checkpoint: %s", exc)
        
        logger.info(f"Loaded FULL checkpoint from {path} (epoch {self.current_epoch})")
