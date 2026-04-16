"""Loss functions for training."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SoftBCEWithWeights(nn.Module):
    """
    Binary Cross Entropy loss for soft labels with per-sample weights.
    Handles uncertainty in knowledge-graph-derived labels.
    """
    
    def __init__(self, reduction: str = 'mean', label_smoothing: float = 0.0):
        """
        Initialize soft BCE loss.
        
        Args:
            reduction: 'mean', 'sum', or 'none'
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(
        self,
        logits: torch.Tensor,
        soft_labels: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute weighted soft BCE loss.
        
        Args:
            logits: (B, C) raw model outputs
            soft_labels: (B, C) soft labels [0, 1]
            weights: (B, C) confidence weights [0, 1]
            
        Returns:
            Loss value
        """
        # Check for NaN/inf in inputs BEFORE clamping
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logger.error(f"Invalid logits detected BEFORE clamping!")
            logger.error(f"  NaN count: {torch.isnan(logits).sum().item()}")
            logger.error(f"  Inf count: {torch.isinf(logits).sum().item()}")
            logger.error(f"  Logits range: [{logits[~torch.isnan(logits) & ~torch.isinf(logits)].min().item():.2f}, {logits[~torch.isnan(logits) & ~torch.isinf(logits)].max().item():.2f}]")
            # Replace NaN/inf with zeros to prevent training crash
            logits = torch.nan_to_num(logits, nan=0.0, posinf=88.0, neginf=-88.0)
        
        # Log extreme logits (even if not inf)
        logit_max = logits.abs().max().item()
        if logit_max > 50.0:
            logger.warning(f"Extreme logits detected: max abs value = {logit_max:.2f}")
        
        # CRITICAL: Clamp logits BEFORE sigmoid to prevent inf
        # Extreme logits (>88 or <-88) cause sigmoid overflow
        logits = torch.clamp(logits, -88.0, 88.0)
        
        # Apply label smoothing
        if self.label_smoothing > 0:
            soft_labels = soft_labels * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        
        # Sigmoid to get probabilities
        probs = torch.sigmoid(logits)
        
        # Check sigmoid output
        if torch.isnan(probs).any() or torch.isinf(probs).any():
            print(f"⚠️  Sigmoid produced NaN/inf!")
            print(f"   Logits range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
            probs = torch.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
        
        # Clamp for numerical stability
        probs = torch.clamp(probs, 1e-7, 1 - 1e-7)
        soft_labels = torch.clamp(soft_labels, 1e-7, 1 - 1e-7)
        
        # BCE with soft labels
        bce = -soft_labels * torch.log(probs) - (1 - soft_labels) * torch.log(1 - probs)
        
        # Check BCE before weighting
        if torch.isnan(bce).any() or torch.isinf(bce).any():
            print(f"⚠️  BCE has NaN/inf BEFORE weighting!")
            print(f"   Probs range: [{probs.min().item():.6f}, {probs.max().item():.6f}]")
            print(f"   Labels range: [{soft_labels.min().item():.6f}, {soft_labels.max().item():.6f}]")
            print(f"   NaN in BCE: {torch.isnan(bce).sum().item()}/{bce.numel()}")
            print(f"   Inf in BCE: {torch.isinf(bce).sum().item()}/{bce.numel()}")
            # Replace invalid values
            bce = torch.nan_to_num(bce, nan=0.0, posinf=10.0, neginf=0.0)
        
        # Apply weights
        weighted_bce = bce * weights
        
        # Final safety check
        if torch.isnan(weighted_bce).any() or torch.isinf(weighted_bce).any():
            print(f"⚠️  Weighted BCE has NaN/inf!")
            print(f"   Weights range: [{weights.min().item():.6f}, {weights.max().item():.6f}]")
            return torch.tensor(1.0, device=logits.device, requires_grad=True)
        
        if self.reduction == 'mean':
            return weighted_bce.mean()
        elif self.reduction == 'sum':
            return weighted_bce.sum()
        return weighted_bce


class HybridFindingLoss(nn.Module):
    """
    Combined loss for training with both soft (weak) and hard (supervised) labels.
    Used in Tier 2 when you have some cases with real labels.
    """
    
    def __init__(
        self,
        soft_weight: float = 0.3,
        hard_weight: float = 0.7,
        label_smoothing: float = 0.0,
    ):
        """
        Initialize hybrid loss.
        
        Args:
            soft_weight: Weight for soft label loss
            hard_weight: Weight for hard label loss
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.soft_weight = soft_weight
        self.hard_weight = hard_weight
        self.soft_loss = SoftBCEWithWeights(label_smoothing=label_smoothing)
        self.hard_loss = nn.BCEWithLogitsLoss()
    
    def forward(
        self,
        logits: torch.Tensor,
        soft_labels: torch.Tensor,
        soft_weights: torch.Tensor,
        hard_labels: Optional[torch.Tensor] = None,
        has_hard_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute hybrid loss.
        
        Args:
            logits: Model predictions
            soft_labels: Knowledge-graph derived soft labels
            soft_weights: Confidence weights for soft labels
            hard_labels: Real labels (if available)
            has_hard_labels: Boolean mask indicating which samples have real labels
            
        Returns:
            Combined loss
        """
        # Soft loss (always computed)
        loss = self.soft_weight * self.soft_loss(logits, soft_labels, soft_weights)
        
        # Hard loss (only for samples with real labels)
        if hard_labels is not None and has_hard_labels is not None:
            if has_hard_labels.any():
                hard_mask = has_hard_labels.bool()
                hard_logits = logits[hard_mask]
                hard_targets = hard_labels[hard_mask]
                loss = loss + self.hard_weight * self.hard_loss(hard_logits, hard_targets)
        
        return loss


class FocalLoss(nn.Module):
    """
    Focal loss for handling class imbalance.
    Useful for rare findings.
    """
    
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean',
    ):
        """
        Initialize focal loss.
        
        Args:
            alpha: Weighting factor for positive class
            gamma: Focusing parameter
            reduction: 'mean', 'sum', or 'none'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        """Compute focal loss."""
        probs = torch.sigmoid(logits)
        ce_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        focal_weight = alpha_t * (1 - p_t) ** self.gamma
        
        loss = focal_weight * ce_loss
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class CombinedLoss(nn.Module):
    """
    Combined loss for complete training pipeline.
    Includes finding loss, diagnosis loss, and optionally report loss.
    """
    
    def __init__(
        self,
        finding_loss_weight: float = 1.0,
        diagnosis_loss_weight: float = 1.0,
        report_loss_weight: float = 1.0,
        use_soft_labels: bool = True,
        soft_label_weight: float = 0.3,
        hard_label_weight: float = 0.7,
        label_smoothing: float = 0.0,
        pad_token_id: int = 0,
    ):
        """
        Initialize combined loss.
        
        Args:
            finding_loss_weight: Weight for finding classification loss
            diagnosis_loss_weight: Weight for diagnosis classification loss
            report_loss_weight: Weight for report generation loss
            use_soft_labels: Whether to use soft label loss
            soft_label_weight: Weight for soft labels in hybrid loss
            hard_label_weight: Weight for hard labels in hybrid loss
            label_smoothing: Label smoothing factor
            pad_token_id: Padding token ID for report loss
        """
        super().__init__()
        
        self.finding_loss_weight = finding_loss_weight
        self.diagnosis_loss_weight = diagnosis_loss_weight
        self.report_loss_weight = report_loss_weight
        
        # Finding loss
        if use_soft_labels:
            self.finding_loss_fn = HybridFindingLoss(
                soft_weight=soft_label_weight,
                hard_weight=hard_label_weight,
                label_smoothing=label_smoothing,
            )
        else:
            self.finding_loss_fn = nn.BCEWithLogitsLoss()
        
        # Diagnosis loss
        self.diagnosis_loss_fn = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        
        # Report loss
        self.report_loss_fn = nn.CrossEntropyLoss(ignore_index=pad_token_id)
        
        self.use_soft_labels = use_soft_labels
    
    def forward(
        self,
        finding_logits: torch.Tensor,
        finding_labels: torch.Tensor,
        finding_weights: torch.Tensor,
        diagnosis_logits: torch.Tensor,
        diagnosis_labels: torch.Tensor,
        report_logits: Optional[torch.Tensor] = None,
        report_targets: Optional[torch.Tensor] = None,
        has_hard_labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute combined loss.
        
        Returns:
            Dictionary with 'total_loss' and individual losses
        """
        losses = {}
        
        # Finding loss
        if self.use_soft_labels:
            losses['finding_loss'] = self.finding_loss_fn(
                finding_logits,
                finding_labels,
                finding_weights,
                hard_labels=finding_labels,
                has_hard_labels=has_hard_labels,
            )
        else:
            losses['finding_loss'] = self.finding_loss_fn(finding_logits, finding_labels)
        
        # Diagnosis loss
        losses['diagnosis_loss'] = self.diagnosis_loss_fn(diagnosis_logits, diagnosis_labels)
        
        # Report loss (if applicable)
        if report_logits is not None and report_targets is not None:
            # Reshape for cross entropy: (B*L, V) and (B*L)
            report_logits_flat = report_logits.view(-1, report_logits.size(-1))
            report_targets_flat = report_targets.view(-1)
            losses['report_loss'] = self.report_loss_fn(report_logits_flat, report_targets_flat)
        else:
            losses['report_loss'] = torch.tensor(0.0, device=finding_logits.device)
        
        # Total loss
        losses['total_loss'] = (
            self.finding_loss_weight * losses['finding_loss'] +
            self.diagnosis_loss_weight * losses['diagnosis_loss'] +
            self.report_loss_weight * losses['report_loss']
        )
        
        return losses
