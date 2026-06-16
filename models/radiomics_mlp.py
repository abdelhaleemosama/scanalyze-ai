"""MLP for radiomics feature processing."""

import torch
import torch.nn as nn
from typing import List, Optional
import logging

logger = logging.getLogger(__name__)


class RadiomicsMLP(nn.Module):
    """
    Multi-layer perceptron for processing radiomics features.
    """
    
    def __init__(
        self,
        input_dim: int = 1500,
        hidden_dims: Optional[List[int]] = None,
        output_dim: int = 256,
        dropout: float = 0.3,
        activation: str = "relu",
        batch_norm: bool = True,
        input_norm: bool = True,
    ):
        """
        Initialize the MLP.
        
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output dimension
            dropout: Dropout probability
            activation: Activation function ('relu', 'leaky_relu', 'gelu')
            batch_norm: Whether to use batch normalization
            input_norm: Whether to normalize input features (critical for radiomics!)
        """
        super().__init__()
        
        if hidden_dims is None:
            hidden_dims = [512]
        
        # Input normalization layer (critical for radiomics with extreme values)
        self.input_norm = nn.LayerNorm(input_dim) if input_norm else nn.Identity()
        
        # Build layers
        layers = []
        in_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, hidden_dim))
            
            if batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == "relu":
                layers.append(nn.ReLU(inplace=True))
            elif activation == "leaky_relu":
                layers.append(nn.LeakyReLU(0.1, inplace=True))
            elif activation == "gelu":
                layers.append(nn.GELU())
            
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            in_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(in_dim, output_dim))
        layers.append(nn.ReLU(inplace=True))
        
        self.mlp = nn.Sequential(*layers)
        self.output_dim = output_dim
        
        # Initialize weights
        self._init_weights()
        
        logger.info(f"RadiomicsMLP: {input_dim} -> {hidden_dims} -> {output_dim}")
    
    def _init_weights(self):
        """Initialize weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input features (B, input_dim)
            
        Returns:
            Output features (B, output_dim)
        """
        # Normalize input to handle extreme radiomics values
        x = self.input_norm(x)
        return self.mlp(x)


class NamedRadiomicsEncoder(nn.Module):
    """Order-invariant encoder for semantic radiomics evidence tokens."""

    def __init__(
        self,
        output_dim: int = 256,
        token_dim: int = 128,
        feature_buckets: int = 8192,
        anatomy_buckets: int = 512,
        quality_count: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_embedding = nn.Embedding(feature_buckets, token_dim, padding_idx=0)
        self.anatomy_embedding = nn.Embedding(anatomy_buckets, token_dim, padding_idx=0)
        self.availability_embedding = nn.Embedding(2, token_dim)
        self.quality_embedding = nn.Embedding(quality_count, token_dim)
        self.value_projection = nn.Linear(1, token_dim)
        self.token_encoder = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(token_dim, output_dim),
            nn.GELU(),
        )
        self.attention = nn.Linear(output_dim, 1)
        self.output_dim = output_dim

    def forward(
        self,
        feature_ids: torch.Tensor,
        anatomy_ids: torch.Tensor,
        values: torch.Tensor,
        availability: torch.Tensor,
        quality: torch.Tensor,
        mask: torch.Tensor,
    ):
        tokens = (
            self.feature_embedding(feature_ids)
            + self.anatomy_embedding(anatomy_ids)
            + self.availability_embedding(availability)
            + self.quality_embedding(quality)
            + self.value_projection(values.unsqueeze(-1))
        )
        encoded = self.token_encoder(tokens)
        valid = mask.bool()
        scores = self.attention(encoded).squeeze(-1)
        mask_value = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~valid, mask_value)
        empty = ~valid.any(dim=1)
        if empty.any():
            scores = torch.where(empty.unsqueeze(-1), torch.zeros_like(scores), scores)
        weights = torch.softmax(scores, dim=1) * valid.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        representation = torch.sum(encoded * weights.unsqueeze(-1), dim=1)
        available_fraction = (
            (availability.eq(1) & valid).sum(dim=1).float()
            / valid.sum(dim=1).clamp_min(1).float()
        )
        return representation, available_fraction, weights
