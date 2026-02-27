"""Diagnosis reasoning module."""

import torch
import torch.nn as nn
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class DiagnosisReasoner(nn.Module):
    """
    MLP that reasons from findings to diagnosis.
    Takes finding probabilities and outputs diagnosis classification.
    """
    
    def __init__(
        self,
        num_findings: int = 30,  # Pass explicitly from config/registry
        hidden_dims: Optional[List[int]] = None,
        num_diagnoses: int = 15,  # Pass explicitly from config/registry
        dropout: float = 0.3,
        use_finding_embeddings: bool = False,
    ):
        """
        Initialize the diagnosis reasoner.
        
        Args:
            num_findings: Number of finding inputs
            hidden_dims: Hidden layer dimensions
            num_diagnoses: Number of diagnosis classes
            dropout: Dropout probability
            use_finding_embeddings: Whether to use learnable finding embeddings
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        self.num_findings = num_findings
        self.num_diagnoses = num_diagnoses
        self.use_finding_embeddings = use_finding_embeddings
        
        input_dim = num_findings
        
        if use_finding_embeddings:
            # Learnable embeddings for findings
            self.finding_embeddings = nn.Embedding(num_findings, 32)
            # Each finding probability multiplied with embedding then pooled
            input_dim = 32
        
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
        
        # Output layer
        layers.append(nn.Linear(in_dim, num_diagnoses))
        
        self.classifier = nn.Sequential(*layers)
        
        # Initialize
        self._init_weights()
        
        logger.info(f"DiagnosisReasoner: {num_findings} findings -> {hidden_dims} -> {num_diagnoses} diagnoses")
    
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
    
    def forward(self, finding_probs: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            finding_probs: (B, num_findings) finding probabilities [0, 1]
            
        Returns:
            logits: (B, num_diagnoses) diagnosis logits
        """
        if self.use_finding_embeddings:
            # Weight embeddings by finding probabilities
            batch_size = finding_probs.size(0)
            
            # Get all finding embeddings
            finding_indices = torch.arange(self.num_findings, device=finding_probs.device)
            embeddings = self.finding_embeddings(finding_indices)  # (F, 32)
            
            # Weight by probabilities and sum
            weighted = finding_probs.unsqueeze(-1) * embeddings.unsqueeze(0)  # (B, F, 32)
            pooled = weighted.mean(dim=1)  # (B, 32)
            
            return self.classifier(pooled)
        else:
            return self.classifier(finding_probs)
    
    def predict_proba(self, finding_probs: torch.Tensor) -> torch.Tensor:
        """Get diagnosis probabilities."""
        logits = self.forward(finding_probs)
        return torch.softmax(logits, dim=1)
    
    def predict(self, finding_probs: torch.Tensor) -> torch.Tensor:
        """Get predicted diagnosis index."""
        logits = self.forward(finding_probs)
        return torch.argmax(logits, dim=1)
    
    def get_top_k_diagnoses(
        self,
        finding_probs: torch.Tensor,
        k: int = 3,
    ) -> tuple:
        """
        Get top-k diagnosis predictions with probabilities.
        
        Args:
            finding_probs: (B, num_findings)
            k: Number of top diagnoses to return
            
        Returns:
            indices: (B, k) top diagnosis indices
            probs: (B, k) corresponding probabilities
        """
        logits = self.forward(finding_probs)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probs, k=k, dim=1)
        return top_indices, top_probs


class DiagnosisReasonerWithFeatures(nn.Module):
    """
    Diagnosis reasoner that uses both finding probabilities and image features.
    """
    
    def __init__(
        self,
        num_findings: int = 30,  # Pass explicitly from config/registry
        feature_dim: int = 512,
        hidden_dims: Optional[List[int]] = None,
        num_diagnoses: int = 15,  # Pass explicitly from config/registry
        dropout: float = 0.3,
    ):
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [256, 128]
        
        # Finding processing
        self.finding_proj = nn.Linear(num_findings, 64)
        
        # Feature processing
        self.feature_proj = nn.Linear(feature_dim, 128)
        
        # Combined classifier
        input_dim = 64 + 128
        layers = []
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, num_diagnoses))
        
        self.classifier = nn.Sequential(*layers)
        self.num_diagnoses = num_diagnoses
    
    def forward(
        self,
        finding_probs: torch.Tensor,
        features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            finding_probs: (B, num_findings)
            features: (B, feature_dim) from feature extractor
            
        Returns:
            logits: (B, num_diagnoses)
        """
        finding_emb = torch.relu(self.finding_proj(finding_probs))
        feature_emb = torch.relu(self.feature_proj(features))
        
        combined = torch.cat([finding_emb, feature_emb], dim=1)
        return self.classifier(combined)
