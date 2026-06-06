"""Tier 2 specific trainer for fine-tuning with full labels."""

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

from .trainer import Trainer
from .losses import HybridFindingLoss, CombinedLoss
from models import (
    FeatureExtractor,
    FindingClassifier,
    DiagnosisReasoner,
    ReportGenerator,
    resolve_pretrained_manifest,
)

logger = logging.getLogger(__name__)


class Tier2Trainer(Trainer):
    """
    Trainer for Tier 2: Fine-tuning on fully-labeled dataset.
    Includes report generation training.
    """
    
    def __init__(
        self,
        config,
        feature_extractor: FeatureExtractor,
        finding_classifier: FindingClassifier,
        diagnosis_reasoner: DiagnosisReasoner,
        report_generator: ReportGenerator,
        optimizer: torch.optim.Optimizer,
        scheduler = None,
        device: str = 'cuda',
        mixed_precision: bool = True,
    ):
        """
        Initialize Tier 2 trainer.
        
        Args:
            config: Configuration object
            feature_extractor: Feature extraction model
            finding_classifier: Finding classification model
            diagnosis_reasoner: Diagnosis reasoning model
            report_generator: Report generation model
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to use
            mixed_precision: Use mixed precision training
        """
        self.feature_extractor = feature_extractor
        self.finding_classifier = finding_classifier
        self.diagnosis_reasoner = diagnosis_reasoner
        self.report_generator = report_generator
        
        # Wrap in ModuleList
        model = nn.ModuleList([
            feature_extractor, finding_classifier, 
            diagnosis_reasoner, report_generator
        ])
        
        super().__init__(config, model, optimizer, scheduler, device, mixed_precision)
        
        # Loss function
        self.loss_fn = CombinedLoss(
            finding_loss_weight=config.tier2.finding_loss_weight,
            diagnosis_loss_weight=config.tier2.diagnosis_loss_weight,
            report_loss_weight=config.tier2.report_loss_weight,
            use_soft_labels=False,  # Use hard labels for Tier 2
            pad_token_id=0,
        )
    
    def freeze_early_layers(self):
        """Freeze early CNN layers for fine-tuning."""
        self.feature_extractor.freeze_early_layers()
        logger.info("Froze early CNN layers for fine-tuning")
    
    def _compute_loss(
        self,
        batch: Dict[str, torch.Tensor],
        loss_fn = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Tier 2 losses including report generation."""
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
        
        # Report generation (if available)
        report_logits = None
        report_targets = None
        
        if 'report_ids' in batch and self.report_generator is not None:
            # Teacher forcing: input is report_ids[:-1], target is report_ids[1:]
            report_input = batch['report_ids'][:, :-1]
            report_targets = batch['report_ids'][:, 1:]
            report_mask = batch.get('report_mask', None)
            if report_mask is not None:
                report_mask = report_mask[:, :-1]
            
            report_logits = self.report_generator(
                features,
                batch['diagnosis_label'],
                report_input,
                report_mask,
            )
        
        # Compute combined loss
        losses = self.loss_fn(
            finding_logits=finding_logits,
            finding_labels=batch['finding_labels'],
            finding_weights=batch['finding_weights'],
            diagnosis_logits=diagnosis_logits,
            diagnosis_labels=batch['diagnosis_label'],
            report_logits=report_logits,
            report_targets=report_targets,
            has_hard_labels=batch.get('has_hard_labels'),
        )
        
        return losses
    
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
            'features': features,
        }
    
    def generate_report(
        self,
        batch: Dict[str, torch.Tensor],
        max_length: int = 512,
        num_beams: int = 5,
    ) -> torch.Tensor:
        """Generate report for a batch."""
        self.model.eval()
        
        with torch.no_grad():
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
            
            generated_ids, _ = self.report_generator.generate(
                features,
                batch['diagnosis_label'],
                max_length=max_length,
                num_beams=num_beams,
            )
        
        return generated_ids
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint with all model states."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'finding_classifier_state_dict': self.finding_classifier.state_dict(),
            'diagnosis_reasoner_state_dict': self.diagnosis_reasoner.state_dict(),
            'report_generator_state_dict': self.report_generator.state_dict(),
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
        
        # Save tokenizer name if available (for inference)
        if hasattr(self, 'tokenizer_name') and self.tokenizer_name is not None:
            checkpoint['tokenizer_name'] = self.tokenizer_name
        
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Saved Tier 2 checkpoint: {path}")
    
    def load_checkpoint(self, path: str, load_optimizer: bool = True):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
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
        
        if 'report_generator_state_dict' in checkpoint:
            self.report_generator.load_state_dict(checkpoint['report_generator_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.global_step = checkpoint.get('global_step', 0)
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        logger.info(f"Loaded Tier 2 checkpoint from {path}")
    
    def load_tier1_checkpoint(self, path: str):
        """Load only Tier 1 components from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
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
        
        logger.info(f"Loaded Tier 1 weights from {path}")


def create_tier2_trainer(
    config,
    tier1_checkpoint: Optional[str] = None,
    device: str = 'cuda',
) -> Tier2Trainer:
    """
    Factory function to create Tier 2 trainer with all components.
    
    Args:
        config: Configuration object
        tier1_checkpoint: Path to Tier 1 checkpoint to load
        device: Device to use
        
    Returns:
        Configured Tier2Trainer
    """
    initialization_mode = (
        "random_init_for_ablation"
        if tier1_checkpoint
        else config.model.initialization_mode
    )
    manifest = resolve_pretrained_manifest(
        initialization_mode,
        None if tier1_checkpoint else config.model.pretrained_manifest_path,
    )

    # Create models
    feature_extractor = FeatureExtractor(
        backbone=config.model.backbone,
        initialization_mode=initialization_mode,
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
    
    report_generator = ReportGenerator(
        feature_dim=config.model.fused_feature_dim,
        num_diagnoses=config.data.num_diagnoses,
        vocab_size=config.model.vocab_size,
        d_model=config.model.decoder_dim,
        nhead=config.model.decoder_heads,
        num_decoder_layers=config.model.decoder_layers,
        dim_feedforward=config.model.decoder_ff_dim,
        dropout=config.model.decoder_dropout,
        max_length=config.model.max_report_length,
    ).to(device)
    
    # Load Tier 1 checkpoint if provided
    if tier1_checkpoint:
        checkpoint = torch.load(tier1_checkpoint, map_location=device, weights_only=False)
        feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        feature_extractor.set_pretrained_initialization_report(
            checkpoint.get('pretrained_initialization')
        )
        finding_classifier.load_state_dict(checkpoint['finding_classifier_state_dict'])
        diagnosis_reasoner.load_state_dict(checkpoint['diagnosis_reasoner_state_dict'])
        logger.info(f"Loaded Tier 1 checkpoint from {tier1_checkpoint}")
    
    feature_extractor.configure_backbone_trainability(
        freeze_pretrained_backbone=config.model.freeze_pretrained_backbone,
        unfreeze_layer4=config.model.unfreeze_layer4,
        unfreeze_earlier_layers=config.model.unfreeze_earlier_layers,
    )
    
    # Create optimizer with different learning rates
    optimizer = torch.optim.AdamW([
        {
            'params': [p for p in feature_extractor.backbone_parameters() if p.requires_grad],
            'lr': config.tier2.learning_rate * config.model.backbone_learning_rate_multiplier,
        },
        {
            'params': [p for p in feature_extractor.non_backbone_parameters() if p.requires_grad],
            'lr': config.tier2.learning_rate,
        },
        {'params': finding_classifier.parameters(), 'lr': config.tier2.learning_rate},
        {'params': diagnosis_reasoner.parameters(), 'lr': config.tier2.learning_rate},
        {'params': report_generator.parameters(), 'lr': config.tier2.report_generator_lr},
    ], weight_decay=config.tier2.weight_decay)
    
    # Create scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=5,
        min_lr=config.tier2.min_lr,
    )
    
    # Create trainer
    trainer = Tier2Trainer(
        config=config,
        feature_extractor=feature_extractor,
        finding_classifier=finding_classifier,
        diagnosis_reasoner=diagnosis_reasoner,
        report_generator=report_generator,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        mixed_precision=config.mixed_precision,
    )
    
    return trainer
