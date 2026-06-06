"""Loss functions for training."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class SoftBCEWithWeights(nn.Module):
    """
    Masked binary cross entropy for report-derived assertion targets.

    The weights tensor is an assertion-loss mask. In particular,
    ``not_mentioned`` concepts must have weight zero.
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
        
        # Use F.binary_cross_entropy_with_logits for numerical stability
        # This is more stable than sigmoid + log because it uses log-sum-exp trick
        bce = F.binary_cross_entropy_with_logits(logits, soft_labels, reduction='none')
        
        # Apply weights
        weighted_bce = bce * weights
        
        # Final safety check
        if torch.isnan(weighted_bce).any() or torch.isinf(weighted_bce).any():
            print(f"⚠️  Weighted BCE has NaN/inf after using binary_cross_entropy_with_logits!")
            print(f"   This should not happen - investigating...")
            print(f"   Logits range: [{logits.min().item():.2f}, {logits.max().item():.2f}]")
            print(f"   Labels range: [{soft_labels.min().item():.6f}, {soft_labels.max().item():.6f}]")
            print(f"   Weights range: [{weights.min().item():.6f}, {weights.max().item():.6f}]")
            return torch.tensor(1.0, device=logits.device, requires_grad=True)
        
        if self.reduction == 'mean':
            weight_sum = weights.sum()
            if weight_sum.item() == 0:
                return logits.sum() * 0.0
            return weighted_bce.sum() / weight_sum
        elif self.reduction == 'sum':
            return weighted_bce.sum()
        return weighted_bce


class MaskedAssertionBCE(SoftBCEWithWeights):
    """Semantic name for the V2 findings assertion loss."""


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
        self.hard_loss = MaskedAssertionBCE(label_smoothing=label_smoothing)
    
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
                hard_weights = soft_weights[hard_mask]
                loss = loss + self.hard_weight * self.hard_loss(
                    hard_logits,
                    hard_targets,
                    hard_weights,
                )
        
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
        use_soft_labels: bool = False,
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
            self.finding_loss_fn = MaskedAssertionBCE(label_smoothing=label_smoothing)
        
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
            losses['finding_loss'] = self.finding_loss_fn(
                finding_logits,
                finding_labels,
                finding_weights,
            )
        
        # Diagnosis loss
        losses['diagnosis_loss'] = self.diagnosis_loss_fn(diagnosis_logits, diagnosis_labels)
        
        # Report loss (if applicable)
        if report_logits is not None and report_targets is not None:
            # Check for invalid inputs
            if torch.isnan(report_logits).any() or torch.isinf(report_logits).any():
                print(f"⚠️  Invalid report_logits detected!")
                print(f"   NaN: {torch.isnan(report_logits).sum().item()}, Inf: {torch.isinf(report_logits).sum().item()}")
                report_logits = torch.nan_to_num(report_logits, nan=0.0, posinf=88.0, neginf=-88.0)
            
            if torch.isnan(report_targets).any() or (report_targets < 0).any():
                print(f"⚠️  Invalid report_targets detected!")
                print(f"   NaN: {torch.isnan(report_targets).sum().item()}, Negative: {(report_targets < 0).sum().item()}")
                # Replace invalid targets with pad token
                report_targets = torch.where(
                    torch.isnan(report_targets) | (report_targets < 0),
                    torch.tensor(self.report_loss_fn.ignore_index, device=report_targets.device),
                    report_targets
                )
            
            # Reshape for cross entropy: (B*L, V) and (B*L)
            # Use reshape() instead of view() for non-contiguous tensors
            report_logits_flat = report_logits.reshape(-1, report_logits.size(-1))
            report_targets_flat = report_targets.reshape(-1).long()  # Ensure long type for CE loss
            
            # Compute loss
            report_loss = self.report_loss_fn(report_logits_flat, report_targets_flat)
            
            # Check if loss is valid
            if torch.isnan(report_loss) or torch.isinf(report_loss):
                print(f"⚠️  Report loss is NaN/Inf! Using fallback value 0.0")
                print(f"   Logits range: [{report_logits_flat.min().item():.2f}, {report_logits_flat.max().item():.2f}]")
                print(f"   Targets unique: {torch.unique(report_targets_flat).tolist()}")
                losses['report_loss'] = torch.tensor(0.0, device=finding_logits.device)
            else:
                losses['report_loss'] = report_loss
        else:
            losses['report_loss'] = torch.tensor(0.0, device=finding_logits.device)
        
        # Total loss
        total = (
            self.finding_loss_weight * losses['finding_loss'] +
            self.diagnosis_loss_weight * losses['diagnosis_loss'] +
            self.report_loss_weight * losses['report_loss']
        )
        
        # Final safety check for total loss
        if torch.isnan(total) or torch.isinf(total):
            print(f"⚠️  Total loss is NaN/Inf!")
            print(f"   finding_loss: {losses['finding_loss'].item():.4f}")
            print(f"   diagnosis_loss: {losses['diagnosis_loss'].item():.4f}")
            print(f"   report_loss: {losses['report_loss'].item():.4f}")
            # Use only the valid losses
            total = (
                self.finding_loss_weight * losses['finding_loss'] +
                self.diagnosis_loss_weight * losses['diagnosis_loss']
            )
            print(f"   Using fallback total (without report): {total.item():.4f}")
        
        losses['total_loss'] = total
        
        return losses
