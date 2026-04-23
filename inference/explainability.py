"""
Explainability Module for CT Scan Abnormality Localization - Tier1

Implements Grad-CAM, Grad-CAM++, and Attention visualization for 3D CNN models
to generate heat maps that trace abnormalities back to scan regions.

This module enables:
1. Visual explanations for finding predictions (which regions triggered a finding)
2. Visual explanations for diagnosis predictions
3. Export to NIfTI for viewing in medical imaging software (3D Slicer, ITK-SNAP)

References:
- Grad-CAM: https://arxiv.org/abs/1610.02391
- Grad-CAM++: https://arxiv.org/abs/1710.11063
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class GradCAM3D:
    """
    3D Grad-CAM for volumetric CT scan visualization.
    
    Generates heat maps showing which regions of the CT volume
    contributed most to a specific finding/abnormality prediction.
    
    Example:
        >>> grad_cam = GradCAM3D(feature_extractor, target_layer='layer4')
        >>> result = grad_cam.generate(
        ...     lung_window, mediastinum_window, radiomics,
        ...     classifier, finding_idx=5
        ... )
        >>> heatmap = result['combined_heatmap']  # (D, H, W) numpy array
    """
    
    def __init__(
        self,
        feature_extractor: nn.Module,
        target_layer_name: str = 'layer4',
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            feature_extractor: The FeatureExtractor model
            target_layer_name: Name of the CNN layer to use for CAM
                              (typically the last conv layer - 'layer4')
        """
        self.feature_extractor = feature_extractor
        self.target_layer_name = target_layer_name
        
        # Storage for activations and gradients
        self.activations_lung = None
        self.activations_mediastinum = None
        self.gradients_lung = None
        self.gradients_mediastinum = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layers."""
        
        # Get CNN backbones (handle both old and new architecture)
        if hasattr(self.feature_extractor, 'lung_cnn'):
            # Old architecture
            lung_cnn = self.feature_extractor.lung_cnn
            mediastinum_cnn = self.feature_extractor.mediastinum_cnn
        else:
            # New architecture with DualPathCNN
            lung_cnn = self.feature_extractor.cnn.lung_path
            mediastinum_cnn = self.feature_extractor.cnn.med_path
        
        # Get target layers
        target_lung = getattr(lung_cnn, self.target_layer_name)
        target_mediastinum = getattr(mediastinum_cnn, self.target_layer_name)
        
        # Register hooks for lung pathway
        def save_activation_lung(module, input, output):
            self.activations_lung = output.detach()
        
        def save_gradient_lung(module, grad_input, grad_output):
            self.gradients_lung = grad_output[0].detach()
        
        target_lung.register_forward_hook(save_activation_lung)
        target_lung.register_full_backward_hook(save_gradient_lung)
        
        # Register hooks for mediastinum pathway
        def save_activation_mediastinum(module, input, output):
            self.activations_mediastinum = output.detach()
        
        def save_gradient_mediastinum(module, grad_input, grad_output):
            self.gradients_mediastinum = grad_output[0].detach()
        
        target_mediastinum.register_forward_hook(save_activation_mediastinum)
        target_mediastinum.register_full_backward_hook(save_gradient_mediastinum)
    
    def generate(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
        radiomics_features: torch.Tensor,
        classifier: nn.Module,
        target_class_idx: int,
        normalize: bool = True
    ) -> Dict[str, Union[np.ndarray, float]]:
        """
        Generate Grad-CAM heat maps for a specific class/finding.
        
        Args:
            lung_window: (1, 1, D, H, W) lung window CT volume
            mediastinum_window: (1, 1, D, H, W) mediastinum window CT volume
            radiomics_features: (1, N) radiomics features
            classifier: The classifier model (FindingClassifier or DiagnosisReasoner)
            target_class_idx: Index of the class to explain
            normalize: Whether to normalize heatmap to [0, 1]
        
        Returns:
            Dictionary containing:
                - 'lung_heatmap': (D, H, W) heat map for lung window pathway
                - 'mediastinum_heatmap': (D, H, W) heat map for mediastinum pathway
                - 'combined_heatmap': (D, H, W) fused heat map
                - 'prediction_score': float - the predicted score
        """
        self.feature_extractor.eval()
        classifier.eval()
        
        # Enable gradients
        lung_window = lung_window.clone().requires_grad_(True)
        mediastinum_window = mediastinum_window.clone().requires_grad_(True)
        
        # Forward pass
        features = self.feature_extractor(
            lung_window, mediastinum_window, radiomics_features
        )
        logits = classifier(features)
        
        # Get target score
        target_score = logits[0, target_class_idx]
        prediction_score = torch.sigmoid(target_score).item()
        
        # Backward pass
        self.feature_extractor.zero_grad()
        classifier.zero_grad()
        target_score.backward(retain_graph=True)
        
        # Generate lung heatmap
        lung_heatmap = self._compute_cam(
            self.activations_lung,
            self.gradients_lung,
            lung_window.shape[2:]  # (D, H, W)
        )
        
        # Generate mediastinum heatmap
        mediastinum_heatmap = self._compute_cam(
            self.activations_mediastinum,
            self.gradients_mediastinum,
            mediastinum_window.shape[2:]
        )
        
        # Combine heatmaps
        combined_heatmap = 0.5 * lung_heatmap + 0.5 * mediastinum_heatmap
        
        if normalize:
            lung_heatmap = self._normalize(lung_heatmap)
            mediastinum_heatmap = self._normalize(mediastinum_heatmap)
            combined_heatmap = self._normalize(combined_heatmap)
        
        return {
            'lung_heatmap': lung_heatmap,
            'mediastinum_heatmap': mediastinum_heatmap,
            'combined_heatmap': combined_heatmap,
            'prediction_score': prediction_score
        }
    
    def _compute_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
        target_size: Tuple[int, int, int]
    ) -> np.ndarray:
        """Compute Grad-CAM from activations and gradients."""
        # Global average pooling of gradients -> importance weights
        weights = gradients.mean(dim=(2, 3, 4), keepdim=True)
        
        # Weighted combination of activation maps
        cam = (weights * activations).sum(dim=1, keepdim=True)
        
        # ReLU - only positive contributions
        cam = F.relu(cam)
        
        # Upsample to original volume size
        cam = F.interpolate(
            cam,
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
        
        return cam.squeeze().cpu().numpy()
    
    def _normalize(self, heatmap: np.ndarray) -> np.ndarray:
        """Normalize heatmap to [0, 1] range."""
        heatmap_min = heatmap.min()
        heatmap_max = heatmap.max()
        
        if heatmap_max - heatmap_min > 1e-8:
            heatmap = (heatmap - heatmap_min) / (heatmap_max - heatmap_min)
        else:
            heatmap = np.zeros_like(heatmap)
        
        return heatmap


class GradCAMPlusPlus3D(GradCAM3D):
    """
    3D Grad-CAM++ for better multi-instance localization.
    
    Better at handling multiple occurrences of abnormalities
    (e.g., multiple nodules, bilateral findings).
    """
    
    def _compute_cam(
        self,
        activations: torch.Tensor,
        gradients: torch.Tensor,
        target_size: Tuple[int, int, int]
    ) -> np.ndarray:
        """Compute Grad-CAM++ with improved weighting."""
        grad_2 = gradients ** 2
        grad_3 = gradients ** 3
        
        sum_activations = activations.sum(dim=(2, 3, 4), keepdim=True)
        
        eps = 1e-8
        alpha_num = grad_2
        alpha_denom = 2 * grad_2 + sum_activations * grad_3 + eps
        alpha = alpha_num / alpha_denom
        
        weights = (alpha * F.relu(gradients)).sum(dim=(2, 3, 4), keepdim=True)
        
        cam = (weights * activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        
        cam = F.interpolate(
            cam,
            size=target_size,
            mode='trilinear',
            align_corners=False
        )
        
        return cam.squeeze().cpu().numpy()


class HeatmapVisualizer:
    """
    Production-ready heatmap visualizer with threshold filtering.
    Only shows high-attention regions (no blue noise).
    """
    
    def __init__(self, colormap: str = 'custom', alpha: float = 0.6):
        """
        Args:
            colormap: 'custom' (yellow->red) or matplotlib colormap name
            alpha: Transparency of heatmap overlay (0-1)
        """
        self.colormap = colormap
        self.alpha = alpha
    
    def overlay_on_slice(
        self,
        ct_slice: np.ndarray,
        heatmap_slice: np.ndarray,
        threshold: float = 0.5
    ) -> np.ndarray:
        """
        Overlay heatmap on a single CT slice (production quality).
        Only shows regions with attention > threshold.
        
        Args:
            ct_slice: (H, W) CT image slice
            heatmap_slice: (H, W) heatmap values (0-1)
            threshold: Only show heatmap where value > threshold (default 0.5)
        
        Returns:
            overlay: (H, W, 3) RGB image with transparent overlay
        """
        from matplotlib.colors import LinearSegmentedColormap
        import matplotlib.pyplot as plt
        
        # Normalize CT slice to 0-1
        ct_min, ct_max = ct_slice.min(), ct_slice.max()
        if ct_max > ct_min:
            ct_normalized = (ct_slice - ct_min) / (ct_max - ct_min)
        else:
            ct_normalized = np.zeros_like(ct_slice)
        
        # Create RGB from grayscale CT
        ct_rgb = np.stack([ct_normalized] * 3, axis=-1)
        
        # Create custom colormap (yellow -> orange -> red -> dark red)
        if self.colormap == 'custom':
            colors = ['yellow', 'orange', 'red', 'darkred']
            cmap = LinearSegmentedColormap.from_list('custom', colors, N=100)
        else:
            cmap = plt.get_cmap(self.colormap)
        
        # Apply colormap to heatmap
        heatmap_colored = cmap(heatmap_slice)[:, :, :3]  # RGB only
        
        # Create mask for high-attention regions only
        mask = heatmap_slice > threshold
        
        # Blend only where mask is True
        overlay = ct_rgb.copy()
        overlay[mask] = (1 - self.alpha) * ct_rgb[mask] + self.alpha * heatmap_colored[mask]
        
        return overlay
    
    def create_figure(
        self,
        ct_volume: np.ndarray,
        heatmap_volume: np.ndarray,
        title: str,
        probability: float,
        num_slices: int = 9,
        save_path: Optional[str] = None
    ):
        """
        Create a figure showing slices with highest activations.
        
        Args:
            ct_volume: (D, H, W) CT volume
            heatmap_volume: (D, H, W) heatmap volume
            title: Figure title (e.g., finding name)
            probability: Prediction probability
            num_slices: Number of slices to show
            save_path: Path to save figure
        
        Returns:
            matplotlib figure
        """
        import matplotlib.pyplot as plt
        
        depth = ct_volume.shape[0]
        
        # Find slices with highest activation
        slice_activations = [heatmap_volume[i].max() for i in range(depth)]
        top_slice_indices = np.argsort(slice_activations)[-num_slices:][::-1]
        
        # Create figure
        rows = int(np.ceil(np.sqrt(num_slices)))
        cols = int(np.ceil(num_slices / rows))
        
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
        axes = axes.flatten() if num_slices > 1 else [axes]
        
        fig.suptitle(
            f'{title}\nProbability: {probability:.1%}',
            fontsize=14,
            fontweight='bold'
        )
        
        for idx, slice_idx in enumerate(top_slice_indices):
            if idx >= len(axes):
                break
            
            overlay = self.overlay_on_slice(
                ct_volume[slice_idx],
                heatmap_volume[slice_idx]
            )
            
            axes[idx].imshow(overlay)
            axes[idx].set_title(f'Slice {slice_idx} (max: {slice_activations[slice_idx]:.2f})')
            axes[idx].axis('off')
        
        # Hide unused axes
        for idx in range(len(top_slice_indices), len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            logger.info(f"Saved visualization to {save_path}")
        
        return fig
    
    def create_axial_coronal_sagittal_view(
        self,
        ct_volume: np.ndarray,
        heatmap_volume: np.ndarray,
        title: str,
        save_path: Optional[str] = None
    ):
        """
        Create orthogonal views (axial, coronal, sagittal) at max activation point.
        
        Args:
            ct_volume: (D, H, W) CT volume
            heatmap_volume: (D, H, W) heatmap volume
            title: Figure title
            save_path: Path to save figure
        """
        import matplotlib.pyplot as plt
        
        # Find point of maximum activation
        max_idx = np.unravel_index(np.argmax(heatmap_volume), heatmap_volume.shape)
        z, y, x = max_idx
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(f'{title}\nMax activation at (z={z}, y={y}, x={x})', fontsize=12)
        
        # Axial view (z-plane)
        axial_overlay = self.overlay_on_slice(ct_volume[z], heatmap_volume[z])
        axes[0].imshow(axial_overlay)
        axes[0].set_title(f'Axial (z={z})')
        axes[0].axhline(y, color='cyan', linewidth=0.5)
        axes[0].axvline(x, color='cyan', linewidth=0.5)
        axes[0].axis('off')
        
        # Coronal view (y-plane)
        coronal_ct = ct_volume[:, y, :]
        coronal_heatmap = heatmap_volume[:, y, :]
        coronal_overlay = self.overlay_on_slice(coronal_ct, coronal_heatmap)
        axes[1].imshow(coronal_overlay)
        axes[1].set_title(f'Coronal (y={y})')
        axes[1].axhline(z, color='cyan', linewidth=0.5)
        axes[1].axvline(x, color='cyan', linewidth=0.5)
        axes[1].axis('off')
        
        # Sagittal view (x-plane)
        sagittal_ct = ct_volume[:, :, x]
        sagittal_heatmap = heatmap_volume[:, :, x]
        sagittal_overlay = self.overlay_on_slice(sagittal_ct, sagittal_heatmap)
        axes[2].imshow(sagittal_overlay)
        axes[2].set_title(f'Sagittal (x={x})')
        axes[2].axhline(z, color='cyan', linewidth=0.5)
        axes[2].axvline(y, color='cyan', linewidth=0.5)
        axes[2].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


class ExplainablePredictor:
    """
    Extends the Predictor with explainability capabilities.
    
    Use this for inference when you need heat map visualizations
    showing which regions triggered each finding.
    
    Example:
        >>> predictor = ExplainablePredictor.from_checkpoints(
        ...     checkpoint_path='checkpoints/best_model.pt',
        ...     device='cuda'
        ... )
        >>> results = predictor.predict_with_explanations(
        ...     lung_window, mediastinum_window, radiomics,
        ...     explain_top_k=5
        ... )
        >>> # Access heatmaps
        >>> for finding, explanation in results['explanations'].items():
        ...     heatmap = explanation['combined_heatmap']
        ...     print(f"{finding}: max activation = {heatmap.max():.3f}")
    """
    
    def __init__(
        self,
        feature_extractor: nn.Module,
        finding_classifier: nn.Module,
        diagnosis_reasoner: nn.Module,
        finding_names: List[str],
        diagnosis_names: List[str],
        device: str = 'cuda',
        use_gradcam_pp: bool = True
    ):
        """
        Initialize explainable predictor.
        
        Args:
            feature_extractor: FeatureExtractor model
            finding_classifier: FindingClassifier model
            diagnosis_reasoner: DiagnosisReasoner model
            finding_names: List of finding names
            diagnosis_names: List of diagnosis names
            device: Device to use
            use_gradcam_pp: Use Grad-CAM++ (better for multiple lesions)
        """
        self.device = device
        self.finding_names = finding_names
        self.diagnosis_names = diagnosis_names
        
        # Models
        self.feature_extractor = feature_extractor.to(device).eval()
        self.finding_classifier = finding_classifier.to(device).eval()
        self.diagnosis_reasoner = diagnosis_reasoner.to(device).eval()
        
        # Grad-CAM
        CAMClass = GradCAMPlusPlus3D if use_gradcam_pp else GradCAM3D
        self.grad_cam = CAMClass(self.feature_extractor)
        
        # Visualizer
        self.visualizer = HeatmapVisualizer()
    
    @torch.no_grad()
    def predict(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
        radiomics: torch.Tensor,
    ) -> Dict[str, np.ndarray]:
        """Standard prediction without explanations."""
        lung_window = lung_window.to(self.device)
        mediastinum_window = mediastinum_window.to(self.device)
        radiomics = radiomics.to(self.device)
        
        features = self.feature_extractor(lung_window, mediastinum_window, radiomics)
        finding_logits = self.finding_classifier(features)
        finding_probs = torch.sigmoid(finding_logits)
        diagnosis_logits = self.diagnosis_reasoner(finding_probs)
        diagnosis_probs = torch.softmax(diagnosis_logits, dim=1)
        
        return {
            'finding_probs': finding_probs.cpu().numpy(),
            'diagnosis_probs': diagnosis_probs.cpu().numpy(),
            'features': features.cpu().numpy()
        }
    
    def predict_with_explanations(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
        radiomics: torch.Tensor,
        explain_top_k: int = 5,
        prob_threshold: float = 0.3
    ) -> Dict:
        """
        Predict with Grad-CAM explanations for top findings.
        
        Args:
            lung_window: (1, 1, D, H, W) lung window volume
            mediastinum_window: (1, 1, D, H, W) mediastinum volume
            radiomics: (1, N) radiomics features
            explain_top_k: Number of top findings to explain
            prob_threshold: Minimum probability to explain
        
        Returns:
            Dictionary with predictions and explanations
        """
        # Standard prediction first
        lung_window = lung_window.to(self.device)
        mediastinum_window = mediastinum_window.to(self.device)
        radiomics = radiomics.to(self.device)
        
        with torch.no_grad():
            features = self.feature_extractor(lung_window, mediastinum_window, radiomics)
            finding_logits = self.finding_classifier(features)
            finding_probs = torch.sigmoid(finding_logits)
            diagnosis_logits = self.diagnosis_reasoner(finding_probs)
            diagnosis_probs = torch.softmax(diagnosis_logits, dim=1)
        
        # Get top findings to explain
        probs_np = finding_probs.squeeze().cpu().numpy()
        top_indices = np.argsort(probs_np)[::-1][:explain_top_k]
        
        # Generate explanations for each top finding
        explanations = {}
        for finding_idx in top_indices:
            prob = probs_np[finding_idx]
            finding_name = self.finding_names[finding_idx]
            
            if prob < prob_threshold:
                continue
            
            logger.info(f"Generating Grad-CAM for: {finding_name} (p={prob:.3f})")
            
            cam_result = self.grad_cam.generate(
                lung_window,
                mediastinum_window,
                radiomics,
                self.finding_classifier,
                target_class_idx=finding_idx
            )
            
            explanations[finding_name] = {
                'finding_idx': finding_idx,
                'probability': prob,
                'lung_heatmap': cam_result['lung_heatmap'],
                'mediastinum_heatmap': cam_result['mediastinum_heatmap'],
                'combined_heatmap': cam_result['combined_heatmap']
            }
        
        return {
            'finding_probs': probs_np,
            'diagnosis_probs': diagnosis_probs.cpu().numpy(),
            'predicted_findings': [
                self.finding_names[i] for i in range(len(probs_np)) if probs_np[i] > 0.5
            ],
            'predicted_diagnosis': self.diagnosis_names[diagnosis_probs.argmax().item()],
            'explanations': explanations
        }
    
    def visualize_explanation(
        self,
        ct_volume: np.ndarray,
        explanation: Dict,
        finding_name: str,
        output_dir: str,
        create_orthogonal: bool = True
    ) -> List[str]:
        """
        Create and save visualizations for an explanation.
        
        Args:
            ct_volume: (D, H, W) original CT volume
            explanation: Explanation dict from predict_with_explanations
            finding_name: Name of the finding
            output_dir: Directory to save visualizations
            create_orthogonal: Also create orthogonal view
        
        Returns:
            List of saved file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_paths = []
        
        # Multi-slice figure
        slice_path = output_dir / f"{finding_name.replace(' ', '_')}_slices.png"
        self.visualizer.create_figure(
            ct_volume,
            explanation['combined_heatmap'],
            finding_name,
            explanation['probability'],
            save_path=str(slice_path)
        )
        saved_paths.append(str(slice_path))
        
        # Orthogonal view
        if create_orthogonal:
            ortho_path = output_dir / f"{finding_name.replace(' ', '_')}_orthogonal.png"
            self.visualizer.create_axial_coronal_sagittal_view(
                ct_volume,
                explanation['combined_heatmap'],
                f"{finding_name} ({explanation['probability']:.1%})",
                save_path=str(ortho_path)
            )
            saved_paths.append(str(ortho_path))
        
        return saved_paths


# ============================================================================
# Utility Functions
# ============================================================================

def get_high_activation_regions(
    heatmap: np.ndarray,
    threshold: float = 0.7
) -> List[Dict]:
    """
    Extract bounding boxes around high-activation regions.
    
    Args:
        heatmap: (D, H, W) heatmap volume
        threshold: Activation threshold
    
    Returns:
        List of region dictionaries with bounding boxes and statistics
    """
    from scipy import ndimage
    
    binary = heatmap > threshold
    labeled, num_features = ndimage.label(binary)
    
    regions = []
    for i in range(1, num_features + 1):
        positions = np.where(labeled == i)
        
        if len(positions[0]) < 10:
            continue
        
        bbox = {
            'z_min': int(positions[0].min()),
            'z_max': int(positions[0].max()),
            'y_min': int(positions[1].min()),
            'y_max': int(positions[1].max()),
            'x_min': int(positions[2].min()),
            'x_max': int(positions[2].max()),
            'volume_voxels': int(len(positions[0])),
            'max_activation': float(heatmap[labeled == i].max()),
            'mean_activation': float(heatmap[labeled == i].mean()),
            'center': (
                int(np.mean(positions[0])),
                int(np.mean(positions[1])),
                int(np.mean(positions[2]))
            )
        }
        regions.append(bbox)
    
    regions.sort(key=lambda x: x['max_activation'], reverse=True)
    return regions


def save_heatmap_nifti(
    heatmap: np.ndarray,
    affine: np.ndarray,
    save_path: str
):
    """
    Save heatmap as NIfTI for viewing in 3D Slicer, ITK-SNAP, etc.
    
    Args:
        heatmap: (D, H, W) heatmap volume
        affine: 4x4 affine matrix from original DICOM
        save_path: Output path (.nii or .nii.gz)
    """
    try:
        import nibabel as nib
        nifti_img = nib.Nifti1Image(heatmap.astype(np.float32), affine)
        nib.save(nifti_img, save_path)
        logger.info(f"Saved heatmap to {save_path}")
    except ImportError:
        logger.warning("nibabel not installed. Install with: pip install nibabel")


if __name__ == "__main__":
    print("Explainability module for Tier1 loaded successfully!")
    print("\nKey classes:")
    print("  - GradCAM3D: Standard 3D Grad-CAM")
    print("  - GradCAMPlusPlus3D: Improved for multiple lesions")
    print("  - HeatmapVisualizer: Create overlay visualizations")
    print("  - ExplainablePredictor: Full inference with explanations")
    print("\nExample usage:")
    print("  predictor = ExplainablePredictor(...)")
    print("  results = predictor.predict_with_explanations(lung, mediastinum, radiomics)")
    print("  heatmap = results['explanations']['Nodule']['combined_heatmap']")
