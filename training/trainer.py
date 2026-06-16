"""Base trainer class with common functionality."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
from typing import Dict, Optional, Callable, Any
import logging
from tqdm import tqdm
import json
import time

logger = logging.getLogger(__name__)


class Trainer:
    """
    Base trainer class with common training loop functionality.
    """
    
    def __init__(
        self,
        config,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[Any] = None,
        device: str = 'cuda',
        mixed_precision: bool = True,
    ):
        """
        Initialize trainer.
        
        Args:
            config: Configuration object
            model: Model to train
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use
            mixed_precision: Whether to use mixed precision training
        """
        self.config = config
        self.model = model.to(device)
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.mixed_precision = mixed_precision and device == 'cuda'
        
        # Mixed precision scaler
        self.scaler = GradScaler() if self.mixed_precision else None
        
        # Checkpointing
        self.checkpoint_dir = Path(config.checkpoint_dir)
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
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            loss_fn: Loss function
            
        Returns:
            Dictionary of average losses
        """
        self.model.train()
        epoch_losses = {}
        num_batches = len(train_loader)
        
        pbar = tqdm(train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            batch = self._move_to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.mixed_precision:
                with autocast():
                    losses = self._compute_loss(batch, loss_fn)
                
                # Backward pass
                self.scaler.scale(losses['total_loss']).backward()
                
                # Gradient clipping
                if hasattr(self.config, 'gradient_clip') and self.config.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                losses = self._compute_loss(batch, loss_fn)
                losses['total_loss'].backward()
                
                if hasattr(self.config, 'gradient_clip') and self.config.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.gradient_clip)
                
                self.optimizer.step()
            
            # Update scheduler (if step-based)
            if self.scheduler and hasattr(self.scheduler, 'step_batch'):
                self.scheduler.step_batch()
            
            # Track losses
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()
            
            # Update progress bar
            pbar.set_postfix({k: f"{v / (batch_idx + 1):.4f}" for k, v in epoch_losses.items()})
            
            self.global_step += 1
        
        # Average losses
        epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        
        return epoch_losses
    
    @torch.no_grad()
    def validate(
        self,
        val_loader: DataLoader,
        loss_fn: Callable,
    ) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            loss_fn: Loss function
            
        Returns:
            Dictionary of average losses and metrics
        """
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
            
            # Track losses
            for k, v in losses.items():
                if k not in epoch_losses:
                    epoch_losses[k] = 0.0
                epoch_losses[k] += v.item()
            
            # Track predictions for metrics
            if preds is not None:
                all_preds.append(preds)
                all_labels.append(batch.get('finding_labels', batch.get('diagnosis_label')))
        
        # Average losses
        epoch_losses = {k: v / num_batches for k, v in epoch_losses.items()}
        
        # Compute metrics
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
        """
        Full training loop.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            loss_fn: Loss function
            epochs: Number of epochs
            patience: Early stopping patience
            
        Returns:
            Training history
        """
        logger.info(f"Starting training for {epochs} epochs")
        start_time = time.time()
        
        for epoch in range(epochs):
            self.current_epoch = epoch
            
            # Train
            train_losses = self.train_epoch(train_loader, loss_fn)
            
            # Validate
            val_losses = self.validate(val_loader, loss_fn)
            
            # Update scheduler (if epoch-based)
            if self.scheduler:
                if hasattr(self.scheduler, 'step'):
                    self.scheduler.step(val_losses['total_loss'])
            
            # Log
            self._log_epoch(train_losses, val_losses)
            
            # Track history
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
            
            # Periodic checkpoint
            if (epoch + 1) % self.config.tier1.save_every == 0:
                self.save_checkpoint(f'epoch_{epoch + 1}.pth')
            
            # Early stopping
            if self.patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        elapsed = time.time() - start_time
        logger.info(f"Training complete in {elapsed / 60:.2f} minutes")
        
        # Save final checkpoint
        self.save_checkpoint('final.pth')
        
        return self.history
    
    def _move_to_device(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Move batch tensors to device."""
        return {
            k: v.to(self.device) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
    
    def _compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn: Callable,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute loss. Override in subclasses.
        """
        raise NotImplementedError
    
    def _get_predictions(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """
        Get model predictions. Override in subclasses.
        """
        return None
    
    def _compute_metrics(
        self,
        all_preds: list,
        all_labels: list,
    ) -> Dict[str, float]:
        """
        Compute evaluation metrics. Override in subclasses.
        """
        return {}
    
    def _log_epoch(
        self,
        train_losses: Dict[str, float],
        val_losses: Dict[str, float],
    ):
        """Log epoch results."""
        logger.info(
            f"Epoch {self.current_epoch + 1}: "
            f"Train Loss: {train_losses['total_loss']:.4f}, "
            f"Val Loss: {val_losses['total_loss']:.4f}"
        )
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else {},
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # Save DataRegistry state if available
        if hasattr(self, 'registry') and self.registry is not None:
            checkpoint['registry_state'] = self.registry.to_dict()
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint: {path}")
        
        if is_best:
            logger.info(f"New best model (val_loss: {self.best_val_loss:.4f})")
    
    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.history = checkpoint.get('history', {'train_loss': [], 'val_loss': [], 'metrics': []})
        
        logger.info(f"Loaded checkpoint from {path} (epoch {self.current_epoch})")
