"""Tier 1 specific trainer for diagnosis-only training."""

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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from .trainer import Trainer
from .losses import MaskedAssertionBCE
from models import (
    FeatureExtractor,
    FindingClassifier,
    DiagnosisReasoner,
    resolve_pretrained_manifest,
)

logger = logging.getLogger(__name__)


class Tier1Trainer(Trainer):
    """
    Trainer for Tier 1 using findings-only masked assertion supervision.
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
        self.finding_loss_fn = MaskedAssertionBCE()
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
        """Get model predictions."""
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
        """Load checkpoint, expanding finding/diagnosis heads if registry grew."""
        from utils.checkpoint import expand_checkpoint_heads
        from knowledge_graph.data_registry import DataRegistry

        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        validate_radiomics_model_contract(
            checkpoint.get('radiomics_contract'),
            checkpoint.get('model_input_mode', 'legacy_npz'),
            self.config.data.radiomics_normalization_path,
            self.config.data.radiomics_feature_buckets,
            self.config.data.radiomics_anatomy_buckets,
            self.config.model.radiomics_ablation_mode,
        )

        old_registry = None
        if 'registry_state' in checkpoint:
            old_registry = DataRegistry.from_dict(checkpoint['registry_state'])

        old_f = old_registry.num_findings if old_registry else self.finding_classifier.num_findings
        old_d = old_registry.num_diagnoses if old_registry else self.diagnosis_reasoner.num_diagnoses
        new_f = self.finding_classifier.num_findings
        new_d = self.diagnosis_reasoner.num_diagnoses

        if new_f != old_f or new_d != old_d:
            checkpoint = expand_checkpoint_heads(checkpoint, old_f, old_d, new_f, new_d)
            load_optimizer = False
            logger.info("Optimizer state skipped — head dimensions changed")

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
    manifest = resolve_pretrained_manifest(
        config.model.initialization_mode,
        config.model.pretrained_manifest_path,
    )

    # Create models
    feature_extractor = FeatureExtractor(
        backbone=config.model.backbone,
        initialization_mode=config.model.initialization_mode,
        pretrained_manifest=manifest,
        cnn_output_dim=config.model.cnn_feature_dim * 2,  # Dual path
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
