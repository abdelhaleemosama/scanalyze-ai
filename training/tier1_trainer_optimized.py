"""
Optimized Tier 1 Trainer with Adaptive Curriculum Learning.

This trainer combines all 11 optimizations:
1. Mixed Precision Training (AMP)
2. Learning Rate Schedulers with Warmup  
3. Gradient Accumulation
4. torch.compile() Support
5. Data Loading Optimizations
6. Model EMA (Exponential Moving Average)
7. Configurable parameters (no hardcoded values)
8. Input Validation & NaN Handling
9. WandB/TensorBoard Logging
10. Adaptive Curriculum Learning (new!)
11. Better Checkpointing (full state)
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, List
import logging
from preprocessing.radiomics_schema import (
    build_radiomics_model_contract,
    validate_radiomics_model_contract,
)
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .trainer_optimized import (
    OptimizedTrainer, AdaptiveCurriculum, ModelEMA,
    get_cosine_schedule_with_warmup, compile_model
)
from .losses import MaskedAssertionBCE
from models import (
    FeatureExtractor,
    FindingClassifier,
    DiagnosisReasoner,
    resolve_pretrained_manifest,
)

logger = logging.getLogger(__name__)


class OptimizedTier1Trainer(OptimizedTrainer):
    """
    Optimized Trainer for Tier 1 with Adaptive Curriculum.
    
    Key features:
    - All base optimizations (AMP, EMA, etc.)
    - Adaptive curriculum learning between Tier 1 and Tier 2 data
    - Dynamic loss weighting based on validation performance
    """
    
    def __init__(
        self,
        config,
        feature_extractor: FeatureExtractor,
        finding_classifier: FindingClassifier,
        diagnosis_reasoner: DiagnosisReasoner,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        device: str = 'cuda',
        # Optimization configs
        mixed_precision: bool = True,
        gradient_accumulation_steps: int = 1,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        nan_detection: bool = True,
        use_wandb: bool = False,
        use_tensorboard: bool = True,
        compile_models: bool = False,
        # Adaptive curriculum configs
        use_adaptive_curriculum: bool = True,
        initial_tier1_ratio: float = 0.8,
        curriculum_patience: int = 3,
    ):
        """
        Initialize Optimized Tier 1 trainer.
        
        Args:
            config: Configuration object
            feature_extractor: Feature extraction model
            finding_classifier: Finding classification model
            diagnosis_reasoner: Diagnosis reasoning model
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use
            mixed_precision: Use mixed precision training
            gradient_accumulation_steps: Number of gradient accumulation steps
            use_ema: Use Exponential Moving Average
            ema_decay: EMA decay rate
            nan_detection: Enable NaN detection
            use_wandb: Use WandB logging
            use_tensorboard: Use TensorBoard logging
            compile_models: Use torch.compile
            use_adaptive_curriculum: Enable adaptive curriculum learning
            initial_tier1_ratio: Initial ratio of Tier 1 data
            curriculum_patience: Patience for curriculum adjustment
        """
        # Store individual models
        self.feature_extractor = feature_extractor
        self.finding_classifier = finding_classifier
        self.diagnosis_reasoner = diagnosis_reasoner
        
        # Optionally compile individual models
        if compile_models:
            self.feature_extractor = compile_model(feature_extractor, enabled=True)
            self.finding_classifier = compile_model(finding_classifier, enabled=True)
            self.diagnosis_reasoner = compile_model(diagnosis_reasoner, enabled=True)
        
        # Wrap in ModuleList for unified model
        model = nn.ModuleList([
            self.feature_extractor, 
            self.finding_classifier, 
            self.diagnosis_reasoner
        ])
        
        super().__init__(
            config=config,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=gradient_accumulation_steps,
            use_ema=use_ema,
            ema_decay=ema_decay,
            nan_detection=nan_detection,
            use_wandb=use_wandb,
            use_tensorboard=use_tensorboard,
            compile_model_flag=False,  # Already compiled individual models
        )
        
        # Loss functions
        self.finding_loss_fn = MaskedAssertionBCE()
        self.diagnosis_loss_fn = nn.CrossEntropyLoss()
        
        # Loss weights from config
        self.finding_loss_weight = config.tier1.finding_loss_weight
        self.diagnosis_loss_weight = config.tier1.diagnosis_loss_weight
        
        # OPTIMIZATION 10: Adaptive Curriculum Learning
        self.use_adaptive_curriculum = use_adaptive_curriculum
        self.curriculum = AdaptiveCurriculum(
            initial_tier1_ratio=initial_tier1_ratio,
            min_tier1_ratio=0.2,
            max_tier1_ratio=0.9,
            improvement_threshold=0.01,
            patience=curriculum_patience,
            adjustment_rate=0.05,
        ) if use_adaptive_curriculum else None
        
        logger.info(f"Optimized Tier 1 Trainer initialized:")
        logger.info(f"  - Adaptive Curriculum: {use_adaptive_curriculum}")
        if use_adaptive_curriculum:
            logger.info(f"  - Initial Tier 1 ratio: {initial_tier1_ratio:.2f}")
    
    def _compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn=None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Tier 1 losses with full pipeline forward pass."""
        # Forward pass through pipeline
        features = self.feature_extractor(
            batch['lung_window'],
            batch['mediastinum_window'],
            batch.get('radiomics'),
            batch.get('series_mask'),
            patch_series_index=batch.get('patch_series_index'),
            patch_mask=batch.get('patch_mask'),
            radiomics_feature_ids=batch.get('radiomics_feature_ids'),
            radiomics_anatomy_ids=batch.get('radiomics_anatomy_ids'),
            radiomics_values=batch.get('radiomics_values'),
            radiomics_availability=batch.get('radiomics_availability'),
            radiomics_quality=batch.get('radiomics_quality'),
            radiomics_mask=batch.get('radiomics_mask'),
        )
        
        finding_logits = self.finding_classifier(features)
        finding_probs = torch.sigmoid(finding_logits)
        diagnosis_logits = self.diagnosis_reasoner(finding_probs.detach())
        
        # Compute losses
        finding_loss = self.finding_loss_fn(
            finding_logits,
            batch['finding_labels'],
            batch['finding_weights'],
        )
        
        diagnosis_loss = self.diagnosis_loss_fn(
            diagnosis_logits,
            batch['diagnosis_label'],
        )
        
        total_loss = (
            self.finding_loss_weight * finding_loss +
            self.diagnosis_loss_weight * diagnosis_loss
        )
        
        return {
            'total_loss': total_loss,
            'finding_loss': finding_loss,
            'diagnosis_loss': diagnosis_loss,
        }
    
    def _get_predictions(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Get model predictions for metrics computation."""
        features = self.feature_extractor(
            batch['lung_window'],
            batch['mediastinum_window'],
            batch.get('radiomics'),
            batch.get('series_mask'),
            patch_series_index=batch.get('patch_series_index'),
            patch_mask=batch.get('patch_mask'),
            radiomics_feature_ids=batch.get('radiomics_feature_ids'),
            radiomics_anatomy_ids=batch.get('radiomics_anatomy_ids'),
            radiomics_values=batch.get('radiomics_values'),
            radiomics_availability=batch.get('radiomics_availability'),
            radiomics_quality=batch.get('radiomics_quality'),
            radiomics_mask=batch.get('radiomics_mask'),
        )
        
        finding_logits = self.finding_classifier(features)
        finding_probs = torch.sigmoid(finding_logits)
        diagnosis_logits = self.diagnosis_reasoner(finding_probs)
        
        return {
            'finding_probs': finding_probs,
            'diagnosis_logits': diagnosis_logits,
        }
    
    def _compute_metrics(
        self,
        all_preds: List[Dict[str, torch.Tensor]],
        all_labels: List[torch.Tensor],
    ) -> Dict[str, float]:
        """Compute evaluation metrics."""
        if not all_preds:
            return {}
        
        # Concatenate predictions
        finding_probs = torch.cat([p['finding_probs'] for p in all_preds], dim=0).cpu().numpy()
        diagnosis_logits = torch.cat([p['diagnosis_logits'] for p in all_preds], dim=0).cpu().numpy()
        
        # Get labels
        diagnosis_labels = torch.cat(all_labels, dim=0).cpu().numpy()
        
        # Diagnosis metrics
        diagnosis_preds = diagnosis_logits.argmax(axis=1)
        diagnosis_acc = accuracy_score(diagnosis_labels, diagnosis_preds)
        
        try:
            diagnosis_f1 = f1_score(diagnosis_labels, diagnosis_preds, average='macro', zero_division=0)
        except:
            diagnosis_f1 = 0.0
        
        return {
            'diagnosis_accuracy': diagnosis_acc,
            'diagnosis_f1': diagnosis_f1,
        }
    
    def fit_with_curriculum(
        self,
        tier1_loader: DataLoader,
        tier2_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn,
        epochs: int,
        patience: int = 10,
    ) -> Dict[str, list]:
        """
        Training loop with adaptive curriculum learning.
        
        Dynamically adjusts the mix of Tier 1 and Tier 2 data based on
        validation performance.
        
        Args:
            tier1_loader: DataLoader for Tier 1 (diagnosis-only) data
            tier2_loader: DataLoader for Tier 2 (full labels) data
            val_loader: Validation DataLoader
            loss_fn: Loss function
            epochs: Number of epochs
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        if not self.use_adaptive_curriculum:
            logger.warning("Adaptive curriculum not enabled. Using standard training.")
            return self.fit(tier1_loader, val_loader, loss_fn, epochs, patience)
        
        logger.info(f"Starting training with ADAPTIVE CURRICULUM for {epochs} epochs")
        
        import time
        start_time = time.time()
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Get current curriculum ratio
            tier1_ratio = self.curriculum.tier1_ratio
            tier1_samples, tier2_samples = self.curriculum.get_batch_split(
                tier1_loader.batch_size + tier2_loader.batch_size
            )
            
            logger.info(f"Epoch {epoch + 1} - Tier 1 ratio: {tier1_ratio:.2f}")
            
            # Train with mixed data according to curriculum
            train_losses = self._train_epoch_curriculum(
                tier1_loader, tier2_loader, loss_fn, tier1_ratio
            )
            
            # Validate
            val_losses = self.validate(val_loader, loss_fn)
            
            # Update curriculum based on validation loss
            new_ratio = self.curriculum.step(val_losses['total_loss'])
            
            # Update scheduler
            if self.scheduler:
                if hasattr(self.scheduler, 'step'):
                    self.scheduler.step(val_losses['total_loss'])
            
            # Log with curriculum info
            self.exp_logger.log({
                'train_loss': train_losses['total_loss'],
                'val_loss': val_losses['total_loss'],
                'learning_rate': self.optimizer.param_groups[0]['lr'],
                'tier1_ratio': tier1_ratio,
                'epoch': epoch + 1,
                **{f'val_{k}': v for k, v in val_losses.items() if k != 'total_loss'}
            }, step=self.global_step)
            
            self._log_epoch(train_losses, val_losses)
            logger.info(f"  Tier 1 ratio: {tier1_ratio:.2f} → {new_ratio:.2f}")
            
            # History
            self.history['train_loss'].append(train_losses['total_loss'])
            self.history['val_loss'].append(val_losses['total_loss'])
            self.history['metrics'].append({**val_losses, 'tier1_ratio': tier1_ratio})
            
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
        logger.info(f"Training with adaptive curriculum complete in {elapsed / 60:.2f} minutes")
        
        self.save_checkpoint('final.pth')
        self.exp_logger.finish()
        
        return self.history
    
    def _train_epoch_curriculum(
        self,
        tier1_loader: DataLoader,
        tier2_loader: DataLoader,
        loss_fn,
        tier1_ratio: float,
    ) -> Dict[str, float]:
        """Train for one epoch with curriculum-weighted data."""
        self.model.train()
        epoch_losses = {}
        
        # Get iterators
        tier1_iter = iter(tier1_loader)
        tier2_iter = iter(tier2_loader)
        
        # Calculate total batches
        tier1_batches = int(len(tier1_loader) * tier1_ratio)
        tier2_batches = int(len(tier2_loader) * (1 - tier1_ratio))
        total_batches = tier1_batches + tier2_batches
        
        if total_batches == 0:
            total_batches = max(len(tier1_loader), len(tier2_loader))
        
        self.optimizer.zero_grad()
        batch_count = 0
        
        from tqdm import tqdm
        pbar = tqdm(range(total_batches), desc=f"Epoch {self.current_epoch + 1} (Curriculum)")
        
        for batch_idx in pbar:
            # Select data source based on curriculum
            use_tier1 = np.random.random() < tier1_ratio
            
            try:
                if use_tier1:
                    batch = next(tier1_iter)
                else:
                    batch = next(tier2_iter)
            except StopIteration:
                # Reset iterator
                if use_tier1:
                    tier1_iter = iter(tier1_loader)
                    batch = next(tier1_iter)
                else:
                    tier2_iter = iter(tier2_loader)
                    batch = next(tier2_iter)
            
            batch = self._move_to_device(batch)
            if batch_idx == 0:
                patch_mask = batch.get("patch_mask")
                logger.info(
                    "First curriculum batch ready: cases=%s, valid_patches=%s",
                    batch.get("case_id", "<unknown>"),
                    int(patch_mask.sum().item()) if patch_mask is not None else "legacy",
                )
            
            # Forward/backward with AMP
            if self.mixed_precision:
                from torch.cuda.amp import autocast
                with autocast():
                    losses = self._compute_loss(batch, loss_fn)
                    scaled_loss = losses['total_loss'] / self.gradient_accumulation_steps
                
                self.scaler.scale(scaled_loss).backward()
            else:
                losses = self._compute_loss(batch, loss_fn)
                scaled_loss = losses['total_loss'] / self.gradient_accumulation_steps
                scaled_loss.backward()
            
            # Update weights
            if (batch_idx + 1) % self.gradient_accumulation_steps == 0 or (batch_idx + 1) == total_batches:
                # Get gradient clip value from tier1 config
                gradient_clip = getattr(self.config.tier1, 'gradient_clip', 1.0)
                
                if self.mixed_precision:
                    self.scaler.unscale_(self.optimizer)
                    if gradient_clip > 0:
                        # Clip gradients BEFORE checking for NaN
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if gradient_clip > 0:
                        # Clip gradients BEFORE optimizer step
                        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), gradient_clip)
                        # Log if gradients were clipped
                        if grad_norm > gradient_clip:
                            logger.debug(f"Clipped gradients: {grad_norm:.2f} → {gradient_clip}")
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                if self.ema:
                    self.ema.update(self.model)
                
                self.global_step += 1
            
            # Track losses
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()
            
            batch_count += 1
            pbar.set_postfix({k: f"{v / batch_count:.4f}" for k, v in epoch_losses.items()})
        
        epoch_losses = {k: v / max(batch_count, 1) for k, v in epoch_losses.items()}
        return epoch_losses
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint with curriculum state."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'finding_classifier_state_dict': self.finding_classifier.state_dict(),
            'diagnosis_reasoner_state_dict': self.diagnosis_reasoner.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'pretrained_initialization': self.feature_extractor.get_pretrained_initialization_report(),
            'parameter_trainability': self.feature_extractor.parameter_trainability_report(),
            'model_input_mode': getattr(self.config.data, 'input_mode', 'legacy_npz'),
            'patch_shape': list(getattr(self.config.data, 'patch_shape', [])),
            'patch_overlap': list(getattr(self.config.data, 'patch_overlap', [])),
            'radiomics_contract': build_radiomics_model_contract(
                self.config.data.radiomics_normalization_path,
                self.config.data.radiomics_feature_buckets,
                self.config.data.radiomics_anatomy_buckets,
                self.config.model.radiomics_ablation_mode,
            ),
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else {},
            # RNG states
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
        
        # Save curriculum state
        if self.curriculum:
            checkpoint['curriculum_state_dict'] = self.curriculum.state_dict()
        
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
        logger.info(f"Saved Tier 1 checkpoint with curriculum state: {path}")
        
        if is_best:
            logger.info(f"New best model (val_loss: {self.best_val_loss:.4f})")
    
    def load_checkpoint(self, path: str, load_optimizer: bool = True, restore_rng: bool = True):
        """Load checkpoint with curriculum state."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        validate_radiomics_model_contract(
            checkpoint.get('radiomics_contract'),
            checkpoint.get('model_input_mode', 'legacy_npz'),
            self.config.data.radiomics_normalization_path,
            self.config.data.radiomics_feature_buckets,
            self.config.data.radiomics_anatomy_buckets,
            self.config.model.radiomics_ablation_mode,
        )
        
        self.feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        self.feature_extractor.set_pretrained_initialization_report(
            checkpoint.get('pretrained_initialization')
        )
        self.finding_classifier.load_state_dict(checkpoint['finding_classifier_state_dict'])
        self.diagnosis_reasoner.load_state_dict(checkpoint['diagnosis_reasoner_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        if self.ema and 'ema_state_dict' in checkpoint:
            self.ema.load_state_dict(checkpoint['ema_state_dict'])
        
        # Load curriculum state
        if self.curriculum and 'curriculum_state_dict' in checkpoint:
            self.curriculum.load_state_dict(checkpoint['curriculum_state_dict'])
        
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
        
        logger.info(f"Loaded Tier 1 checkpoint from {path} (epoch {self.current_epoch})")


def create_optimized_tier1_trainer(config, device: str = 'cuda') -> OptimizedTier1Trainer:
    """
    Factory function to create Optimized Tier 1 trainer with all components.
    
    Args:
        config: Configuration object
        device: Device to use
        
    Returns:
        Configured OptimizedTier1Trainer
    """
    manifest = resolve_pretrained_manifest(
        config.model.initialization_mode,
        config.model.pretrained_manifest_path,
    )

    # Create models
    feature_extractor = FeatureExtractor(
        backbone=config.model.backbone,
        initialization_mode=config.model.initialization_mode,
        pretrained_manifest=manifest,
        cnn_output_dim=config.model.cnn_feature_dim * 2,
        radiomics_input_dim=config.data.radiomics_features_dim,
        radiomics_hidden_dim=config.model.radiomics_hidden_dim,
        radiomics_output_dim=config.model.radiomics_output_dim,
        fused_dim=config.model.fused_feature_dim,
        dropout=config.model.finding_dropout,
        patch_processing_group_size=config.model.patch_processing_group_size,
        radiomics_feature_buckets=config.data.radiomics_feature_buckets,
        radiomics_anatomy_buckets=config.data.radiomics_anatomy_buckets,
        radiomics_ablation_mode=config.model.radiomics_ablation_mode,
    ).to(device)
    feature_extractor.configure_backbone_trainability(
        freeze_pretrained_backbone=config.model.freeze_pretrained_backbone,
        unfreeze_layer4=config.model.unfreeze_layer4,
        unfreeze_earlier_layers=config.model.unfreeze_earlier_layers,
    )
    
    finding_classifier = FindingClassifier(
        input_dim=config.model.fused_feature_dim,
        hidden_dims=config.model.finding_hidden_dims,
        num_findings=config.data.num_findings,
        dropout=config.model.finding_dropout,
    ).to(device)
    
    diagnosis_reasoner = DiagnosisReasoner(
        num_findings=config.data.num_findings,
        hidden_dims=config.model.diagnosis_hidden_dims,
        num_diagnoses=config.data.num_diagnoses,
        dropout=config.model.diagnosis_dropout,
    ).to(device)
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        [
            {
                'params': [p for p in feature_extractor.backbone_parameters() if p.requires_grad],
                'lr': config.tier1.learning_rate * config.model.backbone_learning_rate_multiplier,
            },
            {
                'params': [p for p in feature_extractor.non_backbone_parameters() if p.requires_grad],
                'lr': config.tier1.learning_rate,
            },
            {'params': finding_classifier.parameters(), 'lr': config.tier1.learning_rate},
            {'params': diagnosis_reasoner.parameters(), 'lr': config.tier1.learning_rate},
        ],
        weight_decay=config.tier1.weight_decay,
    )
    
    # Create scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        min_lr=config.tier1.min_lr,
    )
    
    # Get optimization settings from config (with defaults)
    opt_config = getattr(config, 'optimization', None)
    
    trainer = OptimizedTier1Trainer(
        config=config,
        feature_extractor=feature_extractor,
        finding_classifier=finding_classifier,
        diagnosis_reasoner=diagnosis_reasoner,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        # Optimization configs
        mixed_precision=getattr(config, 'mixed_precision', True),
        gradient_accumulation_steps=getattr(opt_config, 'gradient_accumulation_steps', 1) if opt_config else 1,
        use_ema=getattr(opt_config, 'use_ema', True) if opt_config else True,
        ema_decay=getattr(opt_config, 'ema_decay', 0.999) if opt_config else 0.999,
        nan_detection=getattr(opt_config, 'nan_detection', True) if opt_config else True,
        use_wandb=getattr(opt_config, 'use_wandb', False) if opt_config else False,
        use_tensorboard=getattr(opt_config, 'use_tensorboard', True) if opt_config else True,
        compile_models=getattr(opt_config, 'compile_model', False) if opt_config else False,
        # Adaptive curriculum
        use_adaptive_curriculum=True,
        initial_tier1_ratio=0.8,
        curriculum_patience=3,
    )
    
    return trainer
