"""Model interpretation and explainability tools."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class GradCAM3D:
    """
    Grad-CAM for 3D CNNs.
    Generates visual explanations for model predictions.
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: Model to interpret
            target_layer: Layer to extract gradients from
        """
        self.model = model
        self.target_layer = target_layer
        
        # Storage for activations and gradients
        self.activations = None
        self.gradients = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input to model (B, C, D, H, W)
            target_class: Target class index. If None, uses predicted class.
            
        Returns:
            Tuple of (heatmap, predicted_class)
        """
        self.model.eval()
        
        # Forward pass
        input_tensor.requires_grad = True
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        
        # Create one-hot target
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        
        output.backward(gradient=one_hot, retain_graph=True)
        
        # Compute weights (global average pooling of gradients)
        weights = self.gradients.mean(dim=(2, 3, 4), keepdim=True)
        
        # Compute weighted combination of activation maps
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        
        # ReLU
        cam = F.relu(cam)
        
        # Upsample to input size
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='trilinear',
            align_corners=False,
        )
        
        # Normalize
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam, target_class


class AttentionRollout:
    """
    Attention rollout for Transformer-based models.
    Aggregates attention weights across layers.
    """
    
    def __init__(self, model: nn.Module, head_fusion: str = 'mean'):
        """
        Initialize attention rollout.
        
        Args:
            model: Transformer model
            head_fusion: How to fuse attention heads ('mean', 'max', 'min')
        """
        self.model = model
        self.head_fusion = head_fusion
    
    def __call__(
        self,
        attention_weights: List[torch.Tensor],
        discard_ratio: float = 0.1,
    ) -> np.ndarray:
        """
        Compute attention rollout.
        
        Args:
            attention_weights: List of attention weights from each layer
            discard_ratio: Fraction of lowest attention values to discard
            
        Returns:
            Aggregated attention map
        """
        result = torch.eye(attention_weights[0].size(-1))
        
        for attention in attention_weights:
            # Fuse heads
            if self.head_fusion == 'mean':
                attention_heads_fused = attention.mean(dim=1)
            elif self.head_fusion == 'max':
                attention_heads_fused = attention.max(dim=1)[0]
            elif self.head_fusion == 'min':
                attention_heads_fused = attention.min(dim=1)[0]
            else:
                raise ValueError(f"Unknown head fusion: {self.head_fusion}")
            
            # Drop lowest values
            flat = attention_heads_fused.view(attention_heads_fused.size(0), -1)
            num_discard = int(flat.size(-1) * discard_ratio)
            _, indices = flat.topk(flat.size(-1) - num_discard, dim=-1)
            indices = indices.sort(dim=-1)[0]
            
            # Re-normalize
            attention_heads_fused = attention_heads_fused / attention_heads_fused.sum(dim=-1, keepdim=True)
            
            # Add residual connection
            attention_heads_fused = attention_heads_fused + torch.eye(attention_heads_fused.size(-1))
            attention_heads_fused = attention_heads_fused / attention_heads_fused.sum(dim=-1, keepdim=True)
            
            result = torch.matmul(attention_heads_fused, result)
        
        return result.numpy()


def interpret_predictions(
    model,
    input_data: Dict[str, torch.Tensor],
    finding_names: List[str],
    diagnosis_names: List[str],
    device: str = 'cuda',
) -> Dict[str, any]:
    """
    Generate interpretations for model predictions.
    
    Args:
        model: Model to interpret (expects feature extractor with dual path CNN)
        input_data: Dictionary with input tensors
        finding_names: Names of findings
        diagnosis_names: Names of diagnoses
        device: Device to use
        
    Returns:
        Dictionary with interpretations
    """
    model.eval()
    interpretations = {}
    
    # Get predictions
    with torch.no_grad():
        lung_window = input_data['lung_window'].to(device)
        mediastinum_window = input_data['mediastinum_window'].to(device)
        radiomics = input_data['radiomics'].to(device)
        
        features = model.feature_extractor(lung_window, mediastinum_window, radiomics)
        finding_logits = model.finding_classifier(features)
        finding_probs = torch.sigmoid(finding_logits)
        diagnosis_logits = model.diagnosis_reasoner(finding_probs)
        diagnosis_probs = torch.softmax(diagnosis_logits, dim=1)
    
    # Top findings
    finding_probs_np = finding_probs[0].cpu().numpy()
    top_finding_idx = np.argsort(finding_probs_np)[::-1][:5]
    
    interpretations['top_findings'] = [
        {
            'name': finding_names[idx],
            'confidence': float(finding_probs_np[idx]),
        }
        for idx in top_finding_idx
    ]
    
    # Top diagnoses
    diagnosis_probs_np = diagnosis_probs[0].cpu().numpy()
    top_diagnosis_idx = np.argsort(diagnosis_probs_np)[::-1][:3]
    
    interpretations['top_diagnoses'] = [
        {
            'name': diagnosis_names[idx],
            'confidence': float(diagnosis_probs_np[idx]),
        }
        for idx in top_diagnosis_idx
    ]
    
    # Finding to diagnosis reasoning
    # Show which findings contribute most to top diagnosis
    predicted_diagnosis_idx = diagnosis_probs_np.argmax()
    
    interpretations['reasoning'] = {
        'diagnosis': diagnosis_names[predicted_diagnosis_idx],
        'supporting_findings': [
            finding_names[idx]
            for idx in top_finding_idx
            if finding_probs_np[idx] > 0.5
        ],
    }
    
    return interpretations


def get_attention_maps(
    report_generator,
    findings_ids: torch.Tensor,
    findings_mask: torch.Tensor,
    generated_tokens: torch.Tensor,
) -> np.ndarray:
    """
    Extract attention maps from report generator.
    
    Args:
        report_generator: Report generation model
        findings_ids: Findings token IDs
        findings_mask: Findings attention mask
        generated_tokens: Generated token IDs
        
    Returns:
        Attention maps array
    """
    # This would require modifying the report generator to return attention weights
    # For now, return placeholder
    logger.warning("Attention map extraction not implemented for report generator")
    return np.zeros((1, 1))


def saliency_map(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
) -> np.ndarray:
    """
    Compute saliency map using vanilla gradients.
    
    Args:
        model: Model to interpret
        input_tensor: Input tensor
        target_class: Target class for gradients
        
    Returns:
        Saliency map
    """
    model.eval()
    input_tensor.requires_grad = True
    
    # Forward pass
    output = model(input_tensor)
    
    # Backward pass
    model.zero_grad()
    output[0, target_class].backward()
    
    # Get gradient
    saliency = input_tensor.grad.abs()
    
    # Take max across channels
    saliency = saliency.max(dim=1)[0]
    
    # Normalize
    saliency = saliency.squeeze().cpu().numpy()
    saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
    
    return saliency


def integrated_gradients(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_class: int,
    baseline: Optional[torch.Tensor] = None,
    steps: int = 50,
) -> np.ndarray:
    """
    Compute integrated gradients attribution.
    
    Args:
        model: Model to interpret
        input_tensor: Input tensor
        target_class: Target class
        baseline: Baseline input (default: zeros)
        steps: Number of integration steps
        
    Returns:
        Attribution map
    """
    if baseline is None:
        baseline = torch.zeros_like(input_tensor)
    
    # Generate interpolated inputs
    scaled_inputs = [
        baseline + (float(i) / steps) * (input_tensor - baseline)
        for i in range(1, steps + 1)
    ]
    scaled_inputs = torch.stack(scaled_inputs)
    
    # Compute gradients
    model.eval()
    all_grads = []
    
    for scaled_input in scaled_inputs:
        scaled_input.requires_grad = True
        
        output = model(scaled_input.unsqueeze(0))
        model.zero_grad()
        output[0, target_class].backward()
        
        all_grads.append(scaled_input.grad.clone())
    
    # Average gradients
    avg_grads = torch.stack(all_grads).mean(dim=0)
    
    # Integrated gradients
    integrated_grads = (input_tensor - baseline) * avg_grads
    
    # Take absolute value and max across channels
    attribution = integrated_grads.abs().max(dim=0)[0]
    
    # Normalize
    attribution = attribution.squeeze().cpu().numpy()
    attribution = (attribution - attribution.min()) / (attribution.max() - attribution.min() + 1e-8)
    
    return attribution
