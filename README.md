# Scanalyze AI Training — v2

Two-tier sequential training pipeline for the **Scanalyze** chest CT analysis model. This is the production architecture on the `v2` branch and supersedes earlier knowledge-graph-soft-label revisions: v2 trains a four-module pipeline (feature extractor, finding classifier, diagnosis reasoner, opinion candidate generator) on a single fully-annotated dataset using **assertion-based supervision** (`MaskedAssertionBCE`).

## Pipeline at a Glance

```
DICOM + structured JSON report
        │
        ▼
   Preprocessing  ──────────────────────────────────────────────────────────────┐
   (dual windowing, resampling, full-coverage patch extraction,                 │
    PyRadiomics named-feature extraction)                                       │
        │                                                                       │
        ▼                                                                       │
   Case package  ────►  Module 1: 3D CNN Feature Extractor (MedicalNet)         │
   (volumes.h5,                       │                                         │
    radiomics.json,                   │ + Named Radiomics MLP (256-d)           │
    patch_index.json,                 │ + Adaptive Radiomics Gate               │
    case_manifest.json,               ▼                                         │
    PREPROCESSING_COMPLETE)    Fused 512-d study embedding                      │
                                      │   (hierarchical patch + series          │
                                      │    attention aggregator)                │
                                      ▼                                         │
                              Module 2: Finding Classifier (multi-label)        │
                                      │                                         │
                                      ▼                                         │
                              Module 3: Diagnosis Reasoner                      │
                              (uses finding probabilities only —                │
                               architecturally detached from raw features)      │
                                      │                                         │
                                      ▼                                         │
                              Module 4: Opinion Candidate Generator             │
                              (BioClinicalBERT tokenizer, beam search,          │
                               input = tokenized findings text only,            │
                               2–4 ranked opinions with diversity penalty)      │
        ▲                                                                       │
        │                                                                       │
        └───── Tier 1 trains Modules 1–3 ◀───── Tier 2 fine-tunes all 4 ◀──────┘
```

## What "v2" Means

| | v1 (legacy) | **v2 (this branch)** |
|---|---|---|
| Tier 1 supervision | Knowledge-graph-derived soft labels over ~2000 diagnosis-only cases | **MaskedAssertionBCE** on the full single dataset (modules 1–3) |
| Tier 2 supervision | Real finding labels + report generation on ~200 cases | Fine-tune all four modules (incl. **Opinion Candidate Generator**) on the same dataset |
| Findings / diagnoses list | Hardcoded | **DataRegistry** discovers them at runtime from report JSON; fallback list (30 findings, 15 diagnoses) only used offline |
| Report generation | Free-text decoder over fused multimodal features | **Opinion Generator** sees only tokenized findings text — no image features, raw probabilities, or diagnosis labels (grounded reasoning chain) |
| Radiomics | Single global vector | **Named radiomics** per patch (feature ID + anatomy ID tokens, learned embeddings, adaptive availability gate) |
| Patches | Single global volume | **Full-coverage overlapping patches** (96×160×160, overlap 32×48×48) with hierarchical attention aggregation |
| Dataset split | ~2000 + ~200 | **200** cases · 140 train / 30 val / 30 test |

## Features

- Two-tier sequential training with `MaskedAssertionBCE` loss handling four assertion states (present, absent, uncertain, not_mentioned)
- Dual-window 3D CNN (lung window c=-600/w=1500, mediastinum c=+40/w=400) on MedicalNet pre-trained ResNet-50 weights
- **DataRegistry** — runtime discovery of findings and diagnoses from report JSON, with its state saved alongside model checkpoints for inference reproducibility
- Named-radiomics encoder with adaptive availability gate (8192 feature buckets, 512 anatomy buckets, 256-d embedding)
- Hierarchical patch aggregator (attention-weighted patch → series → 512-d study embedding)
- BioClinicalBERT tokenizer (30,522-token vocabulary) for the Opinion Candidate Generator
- Beam search with diversity penalty producing 2–4 ranked opinion candidates
- Scheduled sampling for Tier 2 (ground-truth findings → predicted findings starting at epoch 3, fully switched by epoch 20)
- Integrated anonymization pipeline (PDF reports + DICOM scan matching)
- Single-command execution for the full pipeline or individual stages
- Kaggle / AWS / local platform configs

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Prepare the dataset

The pipeline expects a single anonymized directory (the output of the bundled anonymization stage):

```
/path/to/anonymized/
├── scans/
│   ├── patient_1/         # DICOM files (IMG-0001-00001.dcm ...)
│   ├── patient_2/
│   └── ...
└── reports/
    ├── patient_1.txt      # JSON-inside-.txt, structured assertions
    ├── patient_2.txt
    └── ...
```

Each report carries finding assertions (`present`, `absent`, `uncertain`, or `not_mentioned`), a diagnosis label, and a free-text opinion. The DataRegistry discovers the finding and diagnosis vocabularies by scanning `reports/`.

### 3. Run the pipeline

**Full pipeline** (preprocessing + Tier 1 + Tier 2):

```bash
python run.py --mode full \
    --data_dir /path/to/anonymized \
    --output_dir /path/to/output
```

**Individual stages**:

```bash
# Anonymization (PDF report extraction + DICOM matching)
python run.py --mode anonymize \
    --pdf_reports_dir /path/to/reports_pdf \
    --reports_output_dir /path/to/reports_txt \
    --dicom_root_dir /path/to/labeled_scans \
    --anonymized_scans_dir /path/to/output_scans

# Preprocessing only — produces case packages and enriched reports
python run.py --mode preprocess \
    --data_dir /path/to/anonymized \
    --output_dir /path/to/output

# Tier 1 — modules 1–3 with MaskedAssertionBCE
python run.py --mode tier1 \
    --tier2_data /path/to/output \
    --output_dir /path/to/output

# Tier 2 — fine-tune all four modules from a Tier 1 checkpoint
python run.py --mode tier2 \
    --tier2_data /path/to/output \
    --output_dir /path/to/output \
    --tier1_checkpoint /path/to/tier1_best.pth

# Standalone inference on a DICOM directory
python run.py --mode inference \
    --checkpoint /path/to/final_model.pth \
    --input /path/to/dicom_dir

# Held-out evaluation (AUC-ROC, F1, accuracy, BLEU-4, ROUGE-L)
python run.py --mode evaluate \
    --checkpoint /path/to/final_model.pth \
    --tier2_data /path/to/output
```

After preprocessing, `output_dir/` contains:

```
output/
├── preprocessed/         # Full-coverage case-package directories
│   └── patient_1/
│       ├── PREPROCESSING_COMPLETE
│       ├── case_manifest.json
│       ├── patch_index.json
│       ├── radiomics.json
│       └── volumes.h5
└── reports/              # Enriched JSON reports (one per patient)
```

### 4. Cloud / Kaggle execution

```bash
python run.py --mode full --platform kaggle --config config/cloud_config.yaml
python run.py --mode full --platform aws   --config config/cloud_config.yaml
```

## Training Details

### Tier 1 — Modules 1–3

| | |
|---|---|
| Modules | Feature Extractor, Finding Classifier, Diagnosis Reasoner |
| Epochs | 50 |
| Optimizer | AdamW, lr `1e-6` |
| Batch size | 6 (with gradient accumulation) |
| Backbone | MedicalNet ResNet-50, frozen except `layer4` |
| Finding loss | `MaskedAssertionBCE` — weighted BCE where each finding's assertion state drives target and mask weight |
| Diagnosis loss | `CrossEntropyLoss` on the diagnosis label |
| Total loss | `L = 0.5 · L_findings + 1.0 · L_diagnosis` |
| Extras | Mixed precision, EMA, adaptive curriculum learning |

`MaskedAssertionBCE` assertion targets and weights:

| Assertion | Target | Weight |
|-----------|--------|--------|
| `present` | 1.0 | 1.0 |
| `absent`  | 0.0 | 1.0 |
| `uncertain` | 0.5 | 1.0 |
| `not_mentioned` | 0.0 | **0.0** (excluded from the gradient) |

The `not_mentioned` masking lets the model learn from partially annotated cases without introducing label noise.

### Tier 2 — All Four Modules + Opinion Candidate Generator

| | |
|---|---|
| Modules | Feature Extractor, Finding Classifier, Diagnosis Reasoner, **Opinion Candidate Generator** |
| Epochs | 30 |
| Optimizer | AdamW, lr `1e-5` (general), `1e-4` (Opinion Generator) |
| Batch size | 2 |
| Backbone | Layers 1–3 frozen |
| Finding loss | `MaskedAssertionBCE` (real ground-truth assertions) |
| Diagnosis loss | `CrossEntropyLoss` |
| Report loss | `CrossEntropyLoss` over decoder tokens (padding ignored) |
| Total loss | `L = 1.0 · L_findings + 1.0 · L_diagnosis + 1.0 · L_report` |
| Scheduled sampling | Ground-truth findings → predicted findings; ramps from epoch 3 and fully switches by epoch 20 (deterministic per case via `case_id` hash) |
| Opinion Generator input | **Tokenized findings text only** — no image features, raw probabilities, or diagnosis labels |
| Opinion decoding | Beam search with diversity penalty; produces 2–4 ranked candidates |

Threshold defaults: finding `present` ≥ 0.5, `uncertain` ≥ 0.35.

### Evaluation metrics

| Metric | Component | Target |
|--------|-----------|--------|
| AUC-ROC (mean across findings) | Finding detection | ≥ 0.85 |
| F1 | Finding detection | reported alongside AUC-ROC |
| Accuracy | Diagnosis classification | ≥ 0.82 |
| BLEU-4 | Opinion generation | ≥ 0.38 |
| ROUGE-L | Opinion generation | reported alongside BLEU-4 |
| Inference latency | End-to-end | ≤ 10 minutes per scan |

## Project Structure

```
AI Training Tier1/
├── anonymization/          # PDF report extraction + DICOM scan/report anonymization
├── config/                 # base_config, tier1_config, tier2_config (platform overlays)
├── data/                   # Datasets, augmentation, report NLP parser, report schema, tokenizer
├── knowledge_graph/        # DataRegistry, diagnosis–finding mappings (KG soft labels retained for legacy)
├── models/                 # Four-module pipeline:
│                           #   feature_extractor.py, finding_classifier.py,
│                           #   diagnosis_reasoner.py, opinion_pipeline.py,
│                           #   fusion.py, hierarchical_aggregation.py,
│                           #   radiomics_mlp.py, pretrained.py, report_generator.py
├── preprocessing/          # DICOM loader, dual-window volume processor, full-coverage patch planner,
│                           # PyRadiomics named-feature extractor, case-package writer
├── training/               # tier1_trainer, tier2_trainer, losses (incl. MaskedAssertionBCE)
├── inference/              # Predictor + visualization scaffolding
├── utils/                  # Logging, checkpointing
├── tests/                  # Contract and integration tests
├── run.py                  # Entry point (anonymize | full | preprocess | tier1 | tier2 | inference | evaluate)
├── pyproject.toml
└── requirements.txt
```

> The `knowledge_graph/` directory hosts the **DataRegistry** plus the legacy soft-label generator. v2 supervision is assertion-based; the KG soft-label path is retained for backward compatibility and ablation studies, not for production training.

## DataRegistry

`knowledge_graph/data_registry.py` is the single source of truth for finding and diagnosis vocabularies. It scans report JSON files at runtime, learns the actual label space from the data, and serializes its state alongside model checkpoints. Curated fallback lists (30 findings, 15 diagnoses) exist for offline use when no dataset is mounted. Inference services consume the saved registry state from the checkpoint to guarantee that the model's output dimensions match the training-time label space.

## Preprocessing

For every case the preprocessor performs:

1. DICOM loading with multi-series support (up to four accepted series per study; scouts, localizers, dose reports, and secondary captures are auto-rejected)
2. Dual windowing — **lung** (center −600 HU, width 1500 HU) and **mediastinum** (center +40 HU, width 400 HU)
3. Resampling to `[1.5, 1.0, 1.0]` mm spacing; resize to **128 × 256 × 256** voxels
4. Full-coverage overlapping patch extraction — patch shape **96 × 160 × 160**, overlap **32 × 48 × 48**
5. Named-radiomics extraction via PyRadiomics with a segmentation fallback hierarchy: **TotalSegmentator → HU-based anatomical masks → numpy/scipy**
6. Quality-control flags (artifact rejection, availability masks)
7. Training-time augmentation: rotation, horizontal flip, elastic deformation

Each preprocessed case is written as a self-describing **case package** (see folder structure above).

## Configuration

Defaults live in `config/`. Override via the CLI or a YAML config:

```bash
python run.py --mode tier1 --batch_size 4 --epochs 50 --lr 1e-5
```

```bash
python run.py --mode full --config my_config.yaml
```

YAML config sections: `data`, `model`, `tier1`, `tier2`, plus top-level overrides for shared knobs.

## Hardware Requirements

- **Minimum**: 16 GB RAM, 8 GB VRAM (reduce batch size as needed; mixed precision recommended)
- **Recommended / used for the Phase 2 results**: NVIDIA RTX 3090 (24 GB VRAM), 64 GB RAM, 500 GB SSD
- **Storage**: ~500 GB for preprocessed case packages on a full dataset

## Downstream Consumption

The **AI Inference** service imports this repository's preprocessor and predictor directly so the inference-time path is bit-identical to training. Released model checkpoints carry:

- `feature_extractor_state_dict`, `finding_classifier_state_dict`, `diagnosis_reasoner_state_dict`, `opinion_candidate_generator_state_dict`
- `opinion_contract` (input contract for the Opinion Generator)
- `registry_state` (DataRegistry findings + diagnoses)
- `tokenizer_name` (e.g. `emilyalsentzer/Bio_ClinicalBERT`)

See `AI Inference/README.md` and `AI Inference/RELEASE_BUNDLE_CONTRACT.md` for the full release-bundle contract.

## License

MIT
