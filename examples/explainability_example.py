"""
Example: Using Explainability to Trace Abnormalities to CT Scan Regions

This script demonstrates how to:
1. Load a trained model
2. Run inference on a new CT scan
3. Generate Grad-CAM heat maps for detected findings
4. Visualize which regions of the scan triggered each abnormality
5. Export heat maps for viewing in medical imaging software

Usage:
    python examples/explainability_example.py --dicom-dir /path/to/dicom --checkpoint /path/to/checkpoint.pt
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_with_mock_data():
    """
    Example using mock data to demonstrate the explainability pipeline.
    This shows the expected input/output formats.
    """
    print("=" * 60)
    print("EXPLAINABILITY DEMO - Tracing Abnormalities to CT Regions")
    print("=" * 60)
    
    # Mock data dimensions (matching your actual preprocessing)
    batch_size = 1
    depth, height, width = 128, 256, 256
    num_radiomics = 1500
    num_findings = 30
    
    # Create mock inputs
    lung_window = torch.randn(batch_size, 1, depth, height, width)
    mediastinum_window = torch.randn(batch_size, 1, depth, height, width)
    radiomics = torch.randn(batch_size, num_radiomics)
    
    print(f"\nInput shapes:")
    print(f"  Lung window: {lung_window.shape}")
    print(f"  Mediastinum window: {mediastinum_window.shape}")
    print(f"  Radiomics features: {radiomics.shape}")
    
    # Mock findings for demonstration
    finding_names = [
        "Nodule", "Mass", "Ground Glass Opacity", "Consolidation", 
        "Pleural Effusion", "Pneumothorax", "Emphysema", "Fibrosis",
        "Atelectasis", "Cardiomegaly", "Lymphadenopathy", "Pulmonary Edema",
        "Bronchiectasis", "Interstitial Lung Disease", "Cavitation",
        "Calcification", "Air Trapping", "Mosaic Attenuation", "Tree-in-Bud",
        "Crazy Paving", "Honeycombing", "Traction Bronchiectasis", 
        "Thickening", "Cyst", "Bulla", "Pneumomediastinum", "Rib Fracture",
        "Vertebral Abnormality", "Thyroid Abnormality", "Other"
    ]
    
    # Simulate model predictions (mock probabilities)
    mock_probs = np.random.rand(num_findings) * 0.3  # Low baseline
    mock_probs[0] = 0.87  # Nodule - high probability
    mock_probs[4] = 0.72  # Pleural Effusion - medium-high
    mock_probs[6] = 0.65  # Emphysema - medium
    
    print(f"\n{'=' * 60}")
    print("MOCK PREDICTIONS (simulated)")
    print(f"{'=' * 60}")
    
    # Show top predictions
    top_k = 5
    top_indices = np.argsort(mock_probs)[::-1][:top_k]
    
    print(f"\nTop {top_k} predicted findings:")
    for i, idx in enumerate(top_indices):
        print(f"  {i+1}. {finding_names[idx]}: {mock_probs[idx]:.1%}")
    
    # Simulate Grad-CAM heatmaps
    print(f"\n{'=' * 60}")
    print("GRAD-CAM HEATMAPS (simulated)")
    print(f"{'=' * 60}")
    
    for idx in top_indices[:3]:  # Top 3 findings
        if mock_probs[idx] < 0.5:
            continue
            
        finding_name = finding_names[idx]
        prob = mock_probs[idx]
        
        # Create mock heatmap with localized activation
        heatmap = np.random.rand(depth, height, width) * 0.2
        
        # Add a "lesion" region with high activation
        z_center = np.random.randint(30, 98)
        y_center = np.random.randint(80, 176)
        x_center = np.random.randint(80, 176)
        
        # Create spherical activation region
        for dz in range(-15, 16):
            for dy in range(-20, 21):
                for dx in range(-20, 21):
                    dist = np.sqrt(dz**2 + dy**2 + dx**2)
                    if dist < 20:
                        z, y, x = z_center + dz, y_center + dy, x_center + dx
                        if 0 <= z < depth and 0 <= y < height and 0 <= x < width:
                            activation = 1.0 - (dist / 20)
                            heatmap[z, y, x] = max(heatmap[z, y, x], activation)
        
        # Find max activation location
        max_loc = np.unravel_index(np.argmax(heatmap), heatmap.shape)
        
        print(f"\n{finding_name} (probability: {prob:.1%}):")
        print(f"  Heatmap shape: {heatmap.shape}")
        print(f"  Max activation: {heatmap.max():.3f}")
        print(f"  Max location (z, y, x): {max_loc}")
        print(f"  → This indicates the abnormality is likely in slice {max_loc[0]}")
    
    # Explain the output format
    print(f"\n{'=' * 60}")
    print("OUTPUT FORMAT EXPLANATION")
    print(f"{'=' * 60}")
    
    print("""
The Grad-CAM heatmap is a 3D volume (D, H, W) where:
  - D = depth (number of axial slices) = 128
  - H = height = 256
  - W = width = 256

Each voxel value ranges from 0 to 1:
  - 0.0 = No contribution to the prediction
  - 1.0 = Maximum contribution to the prediction

To visualize:
  1. Overlay the heatmap on the CT scan using a colormap (e.g., 'jet')
  2. Focus on regions with values > 0.5 (or your chosen threshold)
  3. These bright regions show WHERE in the scan the model "looked"
     to make its prediction

This can be used for:
  - Clinical validation (does the model look at the right regions?)
  - Localization (where exactly is the abnormality?)
  - Trust building (showing radiologists why the model made a prediction)
""")
    
    return True


def real_inference_example():
    """
    Template for real inference with your trained models.
    Uncomment and modify paths to use with your actual models.
    """
    print("""
# ============================================================
# REAL INFERENCE TEMPLATE
# ============================================================

# To use this with your actual models:

import torch
from models import FeatureExtractor, FindingClassifier, DiagnosisReasoner
from inference.explainability import ExplainablePredictor, HeatmapVisualizer
from preprocessing import Preprocessor

# 1. Load your trained models
checkpoint = torch.load('checkpoints/best_model.pt')

feature_extractor = FeatureExtractor()
feature_extractor.load_state_dict(checkpoint['feature_extractor'])

finding_classifier = FindingClassifier()
finding_classifier.load_state_dict(checkpoint['finding_classifier'])

diagnosis_reasoner = DiagnosisReasoner()
diagnosis_reasoner.load_state_dict(checkpoint['diagnosis_reasoner'])

# 2. Create explainable predictor
predictor = ExplainablePredictor(
    feature_extractor=feature_extractor,
    finding_classifier=finding_classifier,
    diagnosis_reasoner=diagnosis_reasoner,
    finding_names=TARGET_FINDINGS,  # From knowledge_graph
    diagnosis_names=TARGET_DIAGNOSES,
    device='cuda',
    use_gradcam_pp=True  # Better for multiple lesions
)

# 3. Preprocess your DICOM
preprocessor = Preprocessor()
data = preprocessor.preprocess_case('/path/to/dicom/folder')

lung_window = torch.tensor(data['lung_window']).unsqueeze(0).unsqueeze(0)
mediastinum_window = torch.tensor(data['mediastinum_window']).unsqueeze(0).unsqueeze(0)
radiomics = torch.tensor(data['radiomics']).unsqueeze(0)

# 4. Run inference WITH explanations
results = predictor.predict_with_explanations(
    lung_window, mediastinum_window, radiomics,
    explain_top_k=5,  # Explain top 5 findings
    prob_threshold=0.3  # Only explain findings with prob > 30%
)

# 5. Access results
print("Predicted findings:", results['predicted_findings'])
print("Predicted diagnosis:", results['predicted_diagnosis'])

# 6. Visualize explanations
for finding_name, explanation in results['explanations'].items():
    print(f"\\n{finding_name}: {explanation['probability']:.1%}")
    
    # Get the heatmap
    heatmap = explanation['combined_heatmap']  # (D, H, W) numpy array
    
    # Create visualization
    predictor.visualize_explanation(
        ct_volume=data['lung_window'],  # Original CT for overlay
        explanation=explanation,
        finding_name=finding_name,
        output_dir='./explanations'
    )

# 7. Export for medical imaging software (3D Slicer, ITK-SNAP)
from inference.explainability import save_heatmap_nifti

save_heatmap_nifti(
    heatmap=explanation['combined_heatmap'],
    affine=data.get('affine', np.eye(4)),  # From DICOM metadata
    save_path='./explanations/nodule_heatmap.nii.gz'
)
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Explainability Demo")
    parser.add_argument('--demo', action='store_true', help="Run mock data demo")
    args = parser.parse_args()
    
    # Always run the demo to show capabilities
    example_with_mock_data()
    
    print("\n" + "=" * 60)
    print("TO USE WITH YOUR REAL MODELS:")
    print("=" * 60)
    real_inference_example()
