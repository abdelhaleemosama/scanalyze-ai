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
