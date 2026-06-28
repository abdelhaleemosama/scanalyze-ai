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
    FindingsGenerator,
    ReportGenerator,
    build_opinion_contract,
    deterministic_scheduled_sampling_choice,
    resolve_pretrained_manifest,
    validate_opinion_contract,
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
        self.findings_generator = FindingsGenerator(
            present_threshold=config.tier2.opinion_present_threshold,
            uncertain_threshold=config.tier2.opinion_uncertain_threshold,
        )
    
    def freeze_early_layers(self):
        """Freeze early CNN layers for fine-tuning."""
        self.feature_extractor.freeze_early_layers()
        logger.info("Froze early CNN layers for fine-tuning")

    def scheduled_sampling_probability(self) -> float:
        """Return the deterministic generated-findings probability for this epoch."""
        start = int(self.config.tier2.opinion_scheduled_sampling_start_epoch)
        full = int(self.config.tier2.opinion_scheduled_sampling_full_epoch)
        maximum = float(self.config.tier2.opinion_scheduled_sampling_max_probability)
        if self.current_epoch < start:
            return 0.0
        if full <= start:
            return maximum
        progress = min(1.0, (self.current_epoch - start) / (full - start))
        return maximum * progress

    def _generated_findings_tokens(
        self,
        finding_probs: torch.Tensor,
        sequence_length: int,
        device: torch.device,
    ):
        """Convert predicted findings to the only input accepted by the opinion model."""
        if not hasattr(self, "registry") or self.registry is None:
            raise RuntimeError("Generated-findings opinion input requires a DataRegistry")
        if not hasattr(self, "tokenizer") or self.tokenizer is None:
            raise RuntimeError("Generated-findings opinion input requires the Tier 2 tokenizer")

        texts = [
            self.findings_generator.from_probabilities(
                self.registry.findings,
                probabilities,
            )["text"]
            for probabilities in finding_probs.detach().cpu().tolist()
        ]
        if hasattr(self.tokenizer, "__call__"):
            encoded = self.tokenizer(
                texts,
                max_length=sequence_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return (
                encoded["input_ids"].to(device),
                encoded["attention_mask"].to(device),
            )

        ids = []
        masks = []
        for text in texts:
            encoded = self.tokenizer.encode(text, max_length=sequence_length)
            ids.append(torch.as_tensor(encoded["input_ids"], dtype=torch.long))
            masks.append(torch.as_tensor(encoded["attention_mask"], dtype=torch.long))
        return torch.stack(ids).to(device), torch.stack(masks).to(device)

    def _select_opinion_findings(
        self,
        batch: Dict[str, torch.Tensor],
        finding_probs: torch.Tensor,
        force_generated: bool = False,
    ):
        approved_ids = batch["approved_findings_ids"]
        approved_mask = batch["approved_findings_mask"]
        probability = 1.0 if force_generated else self.scheduled_sampling_probability()
        if probability <= 0.0 or (not self.model.training and not force_generated):
            return approved_ids, approved_mask

        generated_ids, generated_mask = self._generated_findings_tokens(
            finding_probs,
            approved_ids.size(1),
            approved_ids.device,
        )
        if force_generated or probability >= 1.0:
            return generated_ids, generated_mask

        case_ids = batch.get("case_id", [str(index) for index in range(approved_ids.size(0))])
        selectors = []
        for case_id in case_ids:
            selectors.append(
                deterministic_scheduled_sampling_choice(
                    self.current_epoch,
                    str(case_id),
                    probability,
                )
            )
        selector = torch.tensor(selectors, device=approved_ids.device).unsqueeze(1)
        return (
            torch.where(selector, generated_ids, approved_ids),
            torch.where(selector, generated_mask, approved_mask),
        )

    def _opinion_contract(self) -> Dict:
        return build_opinion_contract(
            candidate_count=self.config.tier2.opinion_candidate_count,
            min_candidates=self.config.tier2.opinion_min_candidates,
            max_candidates=self.config.tier2.opinion_max_candidates,
            calibration={
                "temperature": self.config.tier2.opinion_calibration_temperature,
                "bias": self.config.tier2.opinion_calibration_bias,
                "source_split": "unfitted",
            },
            duplicate_similarity=self.config.tier2.opinion_duplicate_similarity,
            diversity_penalty=self.config.tier2.opinion_diversity_penalty,
            present_threshold=self.config.tier2.opinion_present_threshold,
            uncertain_threshold=self.config.tier2.opinion_uncertain_threshold,
            vocab_size=self.report_generator.output_proj.out_features,
            pad_token_id=self.report_generator.pad_token_id,
            bos_token_id=self.report_generator.bos_token_id,
            eos_token_id=self.report_generator.eos_token_id,
        )
    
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
        
        # Opinion generation from findings text only (if available).
        report_logits = None
        report_targets = None
        
        if 'opinion_ids' in batch and self.report_generator is not None:
            findings_ids, findings_mask = self._select_opinion_findings(
                batch,
                finding_probs,
            )
            report_input = batch['opinion_ids'][:, :-1]
            report_targets = batch['opinion_ids'][:, 1:]
            report_mask = batch.get('opinion_mask', None)
            report_mask = report_mask[:, :-1] if report_mask is not None else None
            report_logits = self.report_generator(
                findings_ids=findings_ids,
                target_ids=report_input,
                findings_mask=findings_mask,
                target_mask=report_mask,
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

        # Validation records both approved-findings and generated-findings opinion loss.
        if (
            not self.model.training
            and report_targets is not None
            and self.report_generator is not None
        ):
            generated_ids, generated_mask = self._select_opinion_findings(
                batch,
                finding_probs,
                force_generated=True,
            )
            generated_logits = self.report_generator(
                findings_ids=generated_ids,
                target_ids=batch['opinion_ids'][:, :-1],
                findings_mask=generated_mask,
                target_mask=batch.get('opinion_mask', None)[:, :-1]
                if batch.get('opinion_mask', None) is not None
                else None,
            )
            losses["generated_findings_opinion_loss"] = self.loss_fn.report_loss_fn(
                generated_logits.reshape(-1, generated_logits.size(-1)),
                report_targets.reshape(-1).long(),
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
    
    def generate_opinions(
        self,
        batch: Dict[str, torch.Tensor],
        max_length: int = 512,
        candidate_count: Optional[int] = None,
    ):
        """Generate diverse opinion candidates from generated findings text."""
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
            finding_probs = torch.sigmoid(self.finding_classifier(features))
            findings_ids, findings_mask = self._generated_findings_tokens(
                finding_probs,
                batch["approved_findings_ids"].size(1),
                batch["approved_findings_ids"].device,
            )
            generated_ids, scores = self.report_generator.generate_candidates(
                findings_ids,
                findings_mask=findings_mask,
                max_length=max_length,
                candidate_count=candidate_count
                or self.config.tier2.opinion_candidate_count,
            )

        return generated_ids, scores

    def generate_report(
        self,
        batch: Dict[str, torch.Tensor],
        max_length: int = 512,
        num_beams: int = 8,
    ) -> torch.Tensor:
        """Compatibility helper returning the best findings-only opinion."""
        candidates, _ = self.generate_opinions(
            batch,
            max_length=max_length,
            candidate_count=max(5, num_beams),
        )
        return candidates[:, 0]
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint with all model states."""
        checkpoint = {
            'epoch': self.current_epoch,
            'global_step': self.global_step,
            'feature_extractor_state_dict': self.feature_extractor.state_dict(),
            'finding_classifier_state_dict': self.finding_classifier.state_dict(),
            'diagnosis_reasoner_state_dict': self.diagnosis_reasoner.state_dict(),
            'opinion_candidate_generator_state_dict': self.report_generator.state_dict(),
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
            'opinion_contract': self._opinion_contract(),
            'config': self.config.to_dict() if hasattr(self.config, 'to_dict') else {},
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
        validate_opinion_contract(checkpoint.get("opinion_contract"))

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

        if 'opinion_candidate_generator_state_dict' not in checkpoint:
            raise ValueError("Checkpoint is missing findings-only opinion model weights")
        self.report_generator.load_state_dict(
            checkpoint['opinion_candidate_generator_state_dict']
        )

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
        vocab_size=config.model.vocab_size,
        d_model=config.model.decoder_dim,
        nhead=config.model.decoder_heads,
        num_encoder_layers=config.model.findings_encoder_layers,
        num_decoder_layers=config.model.decoder_layers,
        dim_feedforward=config.model.decoder_ff_dim,
        dropout=config.model.decoder_dropout,
        max_length=config.model.max_report_length,
        pad_token_id=config.model.pad_token_id,
        bos_token_id=config.model.bos_token_id,
        eos_token_id=config.model.eos_token_id,
        diversity_penalty=config.tier2.opinion_diversity_penalty,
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
