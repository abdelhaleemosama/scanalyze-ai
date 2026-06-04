"""Tier 1 specific trainer for diagnosis-only training."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Optional, List
import logging
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .trainer import Trainer
from .losses import SoftBCEWithWeights, CombinedLoss
from models import FeatureExtractor, FindingClassifier, DiagnosisReasoner

logger = logging.getLogger(__name__)


class Tier1Trainer(Trainer):
    """
    Trainer for Tier 1: Pretraining on diagnosis-only dataset.
    Uses knowledge-graph derived soft labels for finding classification.
    """
    
    def __init__(
        self,
        config,
        feature_extractor: FeatureExtractor,
        finding_classifier: FindingClassifier,
        diagnosis_reasoner: DiagnosisReasoner,
        optimizer: torch.optim.Optimizer,
        scheduler = None,
        device: str = 'cuda',
        mixed_precision: bool = True,
    ):
        """
        Initialize Tier 1 trainer.
        
        Args:
            config: Configuration object
            feature_extractor: Feature extraction model
            finding_classifier: Finding classification model
            diagnosis_reasoner: Diagnosis reasoning model
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use
            mixed_precision: Use mixed precision training
        """
        # Create combined model for checkpointing
        self.feature_extractor = feature_extractor
        self.finding_classifier = finding_classifier
        self.diagnosis_reasoner = diagnosis_reasoner
        
        # Wrap in ModuleList for unified model
        model = nn.ModuleList([feature_extractor, finding_classifier, diagnosis_reasoner])
        
        super().__init__(config, model, optimizer, scheduler, device, mixed_precision)
        
        # Loss functions
        self.finding_loss_fn = SoftBCEWithWeights()
        self.diagnosis_loss_fn = nn.CrossEntropyLoss()
        
        self.finding_loss_weight = config.tier1.finding_loss_weight
        self.diagnosis_loss_weight = config.tier1.diagnosis_loss_weight
    
    def _compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Tier 1 losses."""
        # Forward pass through pipeline
        features = self.feature_extractor(
            batch['lung_window'],
            batch['mediastinum_window'],
            batch['radiomics'],
            batch.get('series_mask'),
        )
        
        finding_logits = self.finding_classifier(features)
        finding_probs = torch.sigmoid(finding_logits)
        diagnosis_logits = self.diagnosis_reasoner(finding_probs)
        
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
        """Get model predictions."""
        features = self.feature_extractor(
            batch['lung_window'],
            batch['mediastinum_window'],
            batch['radiomics'],
            batch.get('series_mask'),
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
        
        # Get labels from batch - need to handle differently
        # Labels are in the batch dict, not directly in all_labels
        # This is a simplification - actual implementation would need batch labels
        
        metrics = {}
        
        # Diagnosis accuracy
        diagnosis_preds = diagnosis_logits.argmax(axis=1)
        # Note: We need actual diagnosis labels here - this is placeholder
        # In actual training, labels would be tracked properly
        
        return metrics
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint with individual model states."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'finding_classifier_state_dict': self.finding_classifier.state_dict(),
            'diagnosis_reasoner_state_dict': self.diagnosis_reasoner.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'model_input_mode': 'multi_series',
            'max_series_count': int(getattr(getattr(self.config, 'data', None), 'max_series_count', 4)),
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
        logger.info(f"Saved Tier 1 checkpoint: {path}")
    
    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        self.finding_classifier.load_state_dict(checkpoint['finding_classifier_state_dict'])
        self.diagnosis_reasoner.load_state_dict(checkpoint['diagnosis_reasoner_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        logger.info(f"Loaded Tier 1 checkpoint from {path}")


def create_tier1_trainer(config, device: str = 'cuda') -> Tier1Trainer:
    """
    Factory function to create Tier 1 trainer with all components.
    
    Args:
        config: Configuration object
        device: Device to use
        
    Returns:
        Configured Tier1Trainer
    """
    # Create models
    feature_extractor = FeatureExtractor(
        backbone=config.model.backbone,
        pretrained=True,
        cnn_output_dim=config.model.cnn_feature_dim * 2,  # Dual path
        radiomics_input_dim=config.data.radiomics_features_dim,
        radiomics_hidden_dim=config.model.radiomics_hidden_dim,
        radiomics_output_dim=config.model.radiomics_output_dim,
        fused_dim=config.model.fused_feature_dim,
        dropout=config.model.finding_dropout,
    ).to(device)
    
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
    all_params = (
        list(feature_extractor.parameters()) +
        list(finding_classifier.parameters()) +
        list(diagnosis_reasoner.parameters())
    )
    
    optimizer = torch.optim.AdamW(
        all_params,
        lr=config.tier1.learning_rate,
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
    
    # Create trainer
    trainer = Tier1Trainer(
        config=config,
        feature_extractor=feature_extractor,
        finding_classifier=finding_classifier,
        diagnosis_reasoner=diagnosis_reasoner,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=config.mixed_precision,
    )
    
    return trainer
