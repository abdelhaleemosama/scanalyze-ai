"""Multi-label finding classifier."""

import torch
import torch.nn as nn
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class FindingClassifier(nn.Module):
    """
    Multi-label classifier for detecting radiological findings.
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dims: Optional[List[int]] = None,
        num_findings: int = 30,  # Pass explicitly from config/registry
        dropout: float = 0.3,
    ):
        """
        Initialize the finding classifier.
        
        Args:
            input_dim: Input feature dimension (from feature extractor)
            hidden_dims: Hidden layer dimensions
            num_findings: Number of findings to predict
            dropout: Dropout probability
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        # Build classifier
        layers = []
        in_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            in_dim = hidden_dim
        
        # Output layer (no activation - use BCEWithLogitsLoss)
        layers.append(nn.Linear(in_dim, num_findings))
        
        self.classifier = nn.Sequential(*layers)
        self.num_findings = num_findings
        
        # Initialize
        self._init_weights()
        
        logger.info(f"FindingClassifier: {input_dim} -> {hidden_dims} -> {num_findings}")
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            features: (B, input_dim) features from feature extractor
            
        Returns:
            logits: (B, num_findings) unnormalized predictions
        """
        # Check input for extreme values
        if torch.isnan(features).any() or torch.isinf(features).any():
            logger.error(f"Invalid features in FindingClassifier!")
            logger.error(f"  NaN count: {torch.isnan(features).sum().item()}")
            logger.error(f"  Inf count: {torch.isinf(features).sum().item()}")
            features = torch.nan_to_num(features, nan=0.0, posinf=1e6, neginf=-1e6)
        
        logits = self.classifier(features)
        
        # Check output for extreme values
        if torch.isnan(logits).any() or torch.isinf(logits).any():
            logger.error(f"Invalid logits in FindingClassifier!")
            logger.error(f"  NaN count: {torch.isnan(logits).sum().item()}")
            logger.error(f"  Inf count: {torch.isinf(logits).sum().item()}")
            logger.error(f"  Logits range (valid values): [{logits[~torch.isnan(logits) & ~torch.isinf(logits)].min().item():.2f}, {logits[~torch.isnan(logits) & ~torch.isinf(logits)].max().item():.2f}]")
            logits = torch.nan_to_num(logits, nan=0.0, posinf=88.0, neginf=-88.0)
        elif self.training:
            # Log logit statistics during training
            logit_max = logits.abs().max().item()
            if logit_max > 50.0:
                logger.warning(f"Extreme logits in FindingClassifier: max abs = {logit_max:.2f}, mean = {logits.mean().item():.2f}, std = {logits.std().item():.2f}")
        
        return logits
    
    def predict_proba(self, features: torch.Tensor) -> torch.Tensor:
        """Get probabilities."""
        logits = self.forward(features)
        return torch.sigmoid(logits)

    def finding_score(self, features: torch.Tensor, finding_index: int) -> torch.Tensor:
        """Return one differentiable scalar per sample for targeted attribution."""
        if not 0 <= finding_index < self.num_findings:
            raise IndexError(f"finding_index out of range: {finding_index}")
        return self.forward(features)[:, finding_index]
    
    def predict(self, features: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Get binary predictions."""
        probs = self.predict_proba(features)
        return (probs >= threshold).float()


class AttentionFindingClassifier(nn.Module):
    """
    Finding classifier with self-attention to capture finding correlations.
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        num_findings: int = 30,  # Pass explicitly from config/registry
        num_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        # Project to hidden dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # Create finding queries
        self.finding_queries = nn.Parameter(torch.randn(num_findings, hidden_dim))
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        self.num_findings = num_findings
        
        # Initialize queries
        nn.init.xavier_uniform_(self.finding_queries)
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with attention.
        
        Args:
            features: (B, input_dim)
            
        Returns:
            logits: (B, num_findings)
        """
        batch_size = features.size(0)
        
        # Project features
        features_proj = self.input_proj(features)  # (B, hidden_dim)
        features_proj = features_proj.unsqueeze(1)  # (B, 1, hidden_dim)
        
        # Expand queries for batch
        queries = self.finding_queries.unsqueeze(0).expand(batch_size, -1, -1)  # (B, F, hidden_dim)
        
        # Attention: queries attend to features
        attended, _ = self.attention(queries, features_proj, features_proj)  # (B, F, hidden_dim)
        
        # Project each finding to logit
        logits = self.output_proj(attended).squeeze(-1)  # (B, F)
        
        return logits
