"""Late fusion module for combining CNN and radiomics features."""

import torch
import torch.nn as nn
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class LateFusion(nn.Module):
    """
    Late fusion layer for combining CNN and radiomics features.
    """
    
    def __init__(
        self,
        cnn_dim: int = 4096,
        radiomics_dim: int = 256,
        output_dim: int = 512,
        dropout: float = 0.3,
        fusion_type: str = "concat",
    ):
        """
        Initialize late fusion.
        
        Args:
            cnn_dim: CNN feature dimension
            radiomics_dim: Radiomics feature dimension
            output_dim: Output dimension
            dropout: Dropout probability
            fusion_type: 'concat', 'add', 'bilinear', 'attention'
        """
        super().__init__()
        
        self.fusion_type = fusion_type
        self.output_dim = output_dim
        
        if fusion_type == "concat":
            self.fusion = nn.Sequential(
                nn.Linear(cnn_dim + radiomics_dim, output_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        
        elif fusion_type == "add":
            # Project both to same dimension, then add
            self.cnn_proj = nn.Linear(cnn_dim, output_dim)
            self.radiomics_proj = nn.Linear(radiomics_dim, output_dim)
            self.fusion = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        
        elif fusion_type == "bilinear":
            # Bilinear interaction
            self.bilinear = nn.Bilinear(cnn_dim, radiomics_dim, output_dim)
            self.fusion = nn.Sequential(
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        
        elif fusion_type == "attention":
            # Cross-attention fusion
            self.cnn_proj = nn.Linear(cnn_dim, output_dim)
            self.radiomics_proj = nn.Linear(radiomics_dim, output_dim)
            self.attention = nn.MultiheadAttention(output_dim, num_heads=4, dropout=dropout, batch_first=True)
            self.fusion = nn.Sequential(
                nn.Linear(output_dim * 2, output_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        
        else:
            raise ValueError(f"Unknown fusion type: {fusion_type}")
        
        logger.info(f"LateFusion: type={fusion_type}, output_dim={output_dim}")
    
    def forward(
        self,
        cnn_features: torch.Tensor,
        radiomics_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            cnn_features: (B, cnn_dim)
            radiomics_features: (B, radiomics_dim)
            
        Returns:
            Fused features (B, output_dim)
        """
        if self.fusion_type == "concat":
            combined = torch.cat([cnn_features, radiomics_features], dim=1)
            return self.fusion(combined)
        
        elif self.fusion_type == "add":
            cnn_proj = self.cnn_proj(cnn_features)
            radiomics_proj = self.radiomics_proj(radiomics_features)
            return self.fusion(cnn_proj + radiomics_proj)
        
        elif self.fusion_type == "bilinear":
            combined = self.bilinear(cnn_features, radiomics_features)
            return self.fusion(combined)
        
        elif self.fusion_type == "attention":
            cnn_proj = self.cnn_proj(cnn_features).unsqueeze(1)  # (B, 1, D)
            radiomics_proj = self.radiomics_proj(radiomics_features).unsqueeze(1)  # (B, 1, D)
            
            # Cross attention
            attended, _ = self.attention(cnn_proj, radiomics_proj, radiomics_proj)
            combined = torch.cat([cnn_proj.squeeze(1), attended.squeeze(1)], dim=1)
            return self.fusion(combined)


class GatedFusion(nn.Module):
    """
    Gated fusion mechanism for adaptive feature combination.
    """
    
    def __init__(
        self,
        cnn_dim: int = 4096,
        radiomics_dim: int = 256,
        output_dim: int = 512,
        dropout: float = 0.3,
    ):
        super().__init__()
        
        combined_dim = cnn_dim + radiomics_dim
        
        # Gate network
        self.gate = nn.Sequential(
            nn.Linear(combined_dim, combined_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(combined_dim // 2, 2),
            nn.Softmax(dim=1),
        )
        
        # Projections
        self.cnn_proj = nn.Linear(cnn_dim, output_dim)
        self.radiomics_proj = nn.Linear(radiomics_dim, output_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.output_dim = output_dim
    
    def forward(
        self,
        cnn_features: torch.Tensor,
        radiomics_features: torch.Tensor,
    ) -> torch.Tensor:
        """Gated fusion."""
        combined = torch.cat([cnn_features, radiomics_features], dim=1)
        
        # Compute gates
        gates = self.gate(combined)
        cnn_gate = gates[:, 0:1]
        radiomics_gate = gates[:, 1:2]
        
        # Project features
        cnn_proj = self.cnn_proj(cnn_features)
        radiomics_proj = self.radiomics_proj(radiomics_features)
        
        # Weighted combination
        fused = cnn_gate * cnn_proj + radiomics_gate * radiomics_proj
        
        return self.dropout(fused)
