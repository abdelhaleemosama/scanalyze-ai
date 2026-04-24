# AI Training Tier1 - Two-Tier Training Pipeline

## Overview

This codebase implements a **two-tier training pipeline** for CT chest scan analysis:

- **Tier 1**: Pretrain on large diagnosis-only dataset (~2000 cases) using knowledge-graph-derived soft labels
- **Tier 2**: Fine-tune on small fully-labeled dataset (~200 cases) with real finding labels and report generation

## Features

- ✅ Knowledge Graph integration (SNOMED-CT, RadLex) for soft label generation
- ✅ Soft label loss with confidence weighting
- ✅ 3D CNN feature extraction with MedicalNet pretrained weights
- ✅ PyRadiomics feature fusion
- ✅ Multi-label finding classification
- ✅ Diagnosis reasoning module
- ✅ Conditioned report generation
- ✅ Heavy data augmentation for limited data
- ✅ Single command execution for full pipeline or individual stages
- ✅ Integrated anonymization pipeline (PDF reports + DICOM scan matching)
- ✅ Kaggle/AWS compatible

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare Data

**Tier 1 Dataset** (diagnosis-only, folder structure):
```
/path/to/tier1_data/
├── Lung_Cancer/
│   ├── case_001/
│   │   └── *.dcm (DICOM files)
│   └── case_002/
├── Pneumonia/
├── Tuberculosis/
└── Normal/
```

**Tier 2 Dataset** (fully labeled):
```
/path/to/tier2_data/
├── scans/
│   ├── case_001/
│   │   └── *.dcm
│   └── case_002/
└── reports/
    ├── case_001.json
    └── case_002.json
```

### 3. Run Pipeline

**Full Pipeline (Preprocess + Train Tier1 + Train Tier2):**
```bash
python run.py --mode full \
    --tier1_data /path/to/tier1_data \
    --tier2_data /path/to/tier2_data \
    --output_dir /path/to/output
```

**Individual Stages:**
```bash
# Anonymization (build patient_<N> scan folders + extracted reports)
python run.py --mode anonymize \
    --pdf_reports_dir /path/to/reports_pdf \
    --reports_output_dir /path/to/reports_txt \
    --dicom_root_dir /path/to/labeled_scans \
    --anonymized_scans_dir /path/to/output_scans

# Preprocessing only
python run.py --mode preprocess --tier1_data /path/to/tier1_data --output_dir /path/to/output

# Tier 1 training only
python run.py --mode tier1 --tier1_data /path/to/tier1_data --output_dir /path/to/output

# Tier 2 training only (requires Tier 1 checkpoint)
python run.py --mode tier2 --tier2_data /path/to/tier2_data --output_dir /path/to/output --checkpoint /path/to/tier1_best.pth

# Inference only
python run.py --mode inference --input /path/to/scan --checkpoint /path/to/final_model.pth
```

### 4. Kaggle/AWS Execution

```bash
# Set environment for cloud execution
export CLOUD_ENV=kaggle  # or 'aws'
python run.py --mode full --config config/cloud_config.yaml
```

## Project Structure

```
AI Training Tier1/
├── anonymization/          # Report extraction + scan/report anonymization tools
├── config/                 # Configuration management
├── data/                   # Dataset and data loading
├── knowledge_graph/        # Medical knowledge graph integration
├── models/                 # Neural network architectures
├── preprocessing/          # DICOM processing and feature extraction
├── training/               # Training loops and utilities
├── inference/              # Inference pipeline
├── utils/                  # Utilities and helpers
├── scripts/                # Standalone scripts
├── run.py                  # Main entry point
└── requirements.txt        # Dependencies
```

## Configuration

All configurations are in `config/`. Override via command line or YAML files:

```bash
python run.py --mode tier1 --batch_size 4 --epochs 50 --lr 1e-4
```

Or use a config file:
```bash
python run.py --config my_config.yaml
```

## Hardware Requirements

- **Minimum**: 16GB RAM, 8GB VRAM (reduce batch size if needed)
- **Recommended**: 32GB RAM, 16GB+ VRAM
- **Storage**: ~500GB for preprocessed data (2000 cases)

## License

MIT License
