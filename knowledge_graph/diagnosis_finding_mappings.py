"""
Curated medical knowledge mappings from diagnoses to findings.
Based on medical literature and clinical guidelines.

IMPORTANT: These are CURATED FALLBACKS used when KG APIs are unavailable.
The actual findings and diagnoses used by the system are discovered dynamically
by the DataRegistry (see data_registry.py), which:
  1. Scans data directories for all diagnoses
  2. Queries SNOMED-CT / RadLex KGs for all associated findings
  3. Builds the complete extensible registry at runtime

Each diagnosis maps to findings with confidence scores [0, 1] indicating
how frequently that finding appears with the diagnosis.
"""

from typing import Dict, List
import warnings

# ──────────────────────────────────────────────────────────────────────────────
# DEPRECATED: These hardcoded lists exist ONLY as curated fallbacks.
# Use DataRegistry for all runtime access to findings/diagnoses.
# ──────────────────────────────────────────────────────────────────────────────

# Curated fallback findings (used when KG APIs are unavailable)
CURATED_FINDINGS: List[str] = [
    "nodule",
    "mass",
    "ground_glass_opacity",
    "consolidation",
    "pleural_effusion",
    "lymphadenopathy",
    "cavitation",
    "calcification",
    "atelectasis",
    "bronchiectasis",
    "emphysema",
    "fibrosis",
    "honeycombing",
    "tree_in_bud",
    "air_bronchogram",
    "pneumothorax",
    "cardiomegaly",
    "pericardial_effusion",
    "aortic_aneurysm",
    "pulmonary_embolism",
    "interlobular_septal_thickening",
    "centrilobular_nodules",
    "peribronchial_thickening",
    "mosaic_attenuation",
    "air_trapping",
    "mediastinal_mass",
    "hilar_enlargement",
    "pleural_thickening",
    "rib_fracture",
    "spine_lesion",
]

# Curated fallback diagnoses (used when no data dirs are provided)
CURATED_DIAGNOSES: List[str] = [
    "lung_cancer",
    "adenocarcinoma",
    "squamous_cell_carcinoma",
    "small_cell_lung_cancer",
    "pneumonia",
    "tuberculosis",
    "covid19",
    "pulmonary_fibrosis",
    "copd",
    "emphysema",
    "bronchiectasis",
    "pleural_effusion",
    "pulmonary_embolism",
    "sarcoidosis",
    "normal",
]


# ──────────────────────────────────────────────────────────────────────────────
# BACKWARD COMPATIBILITY: Legacy names that redirect to curated fallbacks.
# Importing code that still uses TARGET_FINDINGS / TARGET_DIAGNOSES will work
# but should be migrated to use DataRegistry.
# ──────────────────────────────────────────────────────────────────────────────

TARGET_FINDINGS = CURATED_FINDINGS
TARGET_DIAGNOSES = CURATED_DIAGNOSES
FINDING_TO_INDEX: Dict[str, int] = {f: i for i, f in enumerate(CURATED_FINDINGS)}
INDEX_TO_FINDING: Dict[int, str] = {i: f for i, f in enumerate(CURATED_FINDINGS)}
DIAGNOSIS_TO_INDEX: Dict[str, int] = {d: i for i, d in enumerate(CURATED_DIAGNOSES)}
INDEX_TO_DIAGNOSIS: Dict[int, str] = {i: d for i, d in enumerate(CURATED_DIAGNOSES)}

# Curated diagnosis-to-findings mapping with confidence scores
# Used as FALLBACK when KG APIs are unavailable.
# Scores are based on prevalence in medical literature.
CURATED_DIAGNOSIS_TO_FINDINGS: Dict[str, Dict[str, float]] = {
    # ==================== LUNG CANCERS ====================
    "lung_cancer": {
        "mass": 0.95,
        "nodule": 0.85,
        "lymphadenopathy": 0.70,
        "pleural_effusion": 0.40,
        "atelectasis": 0.35,
        "cavitation": 0.25,
        "hilar_enlargement": 0.50,
        "mediastinal_mass": 0.30,
    },
    
    "adenocarcinoma": {
        "nodule": 0.90,
        "ground_glass_opacity": 0.75,
        "mass": 0.80,
        "pleural_effusion": 0.35,
        "lymphadenopathy": 0.60,
        "consolidation": 0.30,
    },
    
    "squamous_cell_carcinoma": {
        "mass": 0.95,
        "cavitation": 0.60,
        "atelectasis": 0.50,
        "lymphadenopathy": 0.55,
        "hilar_enlargement": 0.45,
    },
    
    "small_cell_lung_cancer": {
        "mass": 0.85,
        "lymphadenopathy": 0.90,
        "pleural_effusion": 0.45,
        "atelectasis": 0.40,
        "hilar_enlargement": 0.70,
        "mediastinal_mass": 0.60,
    },
    
    # ==================== INFECTIOUS DISEASES ====================
    "pneumonia": {
        "consolidation": 0.90,
        "ground_glass_opacity": 0.70,
        "air_bronchogram": 0.65,
        "pleural_effusion": 0.40,
        "atelectasis": 0.30,
        "centrilobular_nodules": 0.25,
    },
    
    "tuberculosis": {
        "nodule": 0.80,
        "cavitation": 0.70,
        "tree_in_bud": 0.75,
        "lymphadenopathy": 0.65,
        "consolidation": 0.50,
        "calcification": 0.45,
        "pleural_effusion": 0.35,
        "fibrosis": 0.40,
        "centrilobular_nodules": 0.55,
    },
    
    "covid19": {
        "ground_glass_opacity": 0.95,
        "consolidation": 0.60,
        "interlobular_septal_thickening": 0.55,
        "pleural_effusion": 0.20,
        "bronchiectasis": 0.25,
    },
    
    # ==================== INTERSTITIAL LUNG DISEASES ====================
    "pulmonary_fibrosis": {
        "honeycombing": 0.85,
        "fibrosis": 0.95,
        "ground_glass_opacity": 0.60,
        "bronchiectasis": 0.75,
        "interlobular_septal_thickening": 0.70,
        "atelectasis": 0.30,
    },
    
    "sarcoidosis": {
        "lymphadenopathy": 0.95,
        "nodule": 0.70,
        "ground_glass_opacity": 0.40,
        "fibrosis": 0.35,
        "hilar_enlargement": 0.80,
    },
    
    # ==================== AIRWAY DISEASES ====================
    "copd": {
        "emphysema": 0.90,
        "bronchiectasis": 0.50,
        "air_trapping": 0.75,
        "peribronchial_thickening": 0.45,
    },
    
    "emphysema": {
        "emphysema": 1.0,
        "air_trapping": 0.70,
    },
    
    "bronchiectasis": {
        "bronchiectasis": 1.0,
        "peribronchial_thickening": 0.75,
        "tree_in_bud": 0.45,
        "atelectasis": 0.30,
    },
    
    # ==================== PLEURAL DISEASES ====================
    "pleural_effusion": {
        "pleural_effusion": 1.0,
        "atelectasis": 0.60,
        "pleural_thickening": 0.40,
    },
    
    # ==================== VASCULAR DISEASES ====================
    "pulmonary_embolism": {
        "pulmonary_embolism": 1.0,
        "pleural_effusion": 0.45,
        "atelectasis": 0.40,
        "consolidation": 0.30,
    },
    
    "aortic_aneurysm": {
        "aortic_aneurysm": 1.0,
        "mediastinal_mass": 0.60,
        "cardiomegaly": 0.30,
    },
    
    # ==================== SMALL AIRWAY DISEASES ====================
    "small_airway_disease": {
        "air_trapping": 0.90,
        "mosaic_attenuation": 0.75,
        "centrilobular_nodules": 0.50,
        "tree_in_bud": 0.45,
        "bronchiectasis": 0.40,
        "peribronchial_thickening": 0.55,
    },
    
    # ==================== NORMAL ====================
    "normal": {
        # All findings should be absent/low
    },
}

# Backward compatibility alias
DIAGNOSIS_TO_FINDINGS = CURATED_DIAGNOSIS_TO_FINDINGS

# SNOMED-CT codes for findings (for knowledge graph queries)
FINDING_SNOMED_CODES: Dict[str, List[str]] = {
    "nodule": ["427359005"],
    "mass": ["128477000", "309529002"],
    "ground_glass_opacity": ["285305004"],
    "consolidation": ["95436008", "233638006"],
    "pleural_effusion": ["60046008"],
    "lymphadenopathy": ["274895003", "30746006"],
    "cavitation": ["80367001", "232351008"],
    "calcification": ["129748009"],
    "atelectasis": ["46621007"],
    "bronchiectasis": ["12295008"],
    "emphysema": ["87433001"],
    "fibrosis": ["51615001", "196125001"],
    "honeycombing": ["708537004"],
    "tree_in_bud": ["232336000"],
    "air_bronchogram": ["424101005"],
    "pneumothorax": ["36118008"],
    "cardiomegaly": ["8186001"],
    "pericardial_effusion": ["373945007"],
    "aortic_aneurysm": ["67362008"],
    "pulmonary_embolism": ["59282003"],
    "interlobular_septal_thickening": ["449917003"],
    "centrilobular_nodules": ["427359005"],
    "peribronchial_thickening": ["233638006"],
    "mosaic_attenuation": ["285305004"],
    "air_trapping": ["233717005"],
    "mediastinal_mass": ["254639005"],
    "hilar_enlargement": ["274895003"],
    "pleural_thickening": ["78381009"],
    "rib_fracture": ["33737001"],
    "spine_lesion": ["302227002"],
}

# SNOMED-CT codes for diagnoses
DIAGNOSIS_SNOMED_CODES: Dict[str, List[str]] = {
    "lung_cancer": ["254637007", "254626006", "254632001"],
    "adenocarcinoma": ["254626006"],
    "squamous_cell_carcinoma": ["254632001"],
    "small_cell_lung_cancer": ["254637007"],
    "pneumonia": ["233604007", "278516003"],
    "tuberculosis": ["154283005", "186175009"],
    "covid19": ["840539006"],
    "pulmonary_fibrosis": ["196125001", "700250006"],
    "copd": ["13645005"],
    "emphysema": ["87433001"],
    "bronchiectasis": ["12295008"],
    "pleural_effusion": ["60046008"],
    "pulmonary_embolism": ["59282003"],
    "sarcoidosis": ["31541009"],
    "normal": [],
}


def normalize_diagnosis_name(diagnosis: str) -> str:
    """Normalize diagnosis name. Shared by legacy code and DataRegistry."""
    # Convert to lowercase and replace spaces/hyphens
    normalized = diagnosis.lower().strip()
    normalized = normalized.replace(" ", "_").replace("-", "_")
    
    # Handle common variations
    variations = {
        "lung_adenocarcinoma": "adenocarcinoma",
        "nsclc_adenocarcinoma": "adenocarcinoma",
        "squamous_cell": "squamous_cell_carcinoma",
        "scc": "squamous_cell_carcinoma",
        "sclc": "small_cell_lung_cancer",
        "small_cell": "small_cell_lung_cancer",
        "tb": "tuberculosis",
        "pulmonary_tuberculosis": "tuberculosis",
        "corona": "covid19",
        "coronavirus": "covid19",
        "covid": "covid19",
        "ipf": "pulmonary_fibrosis",
        "idiopathic_pulmonary_fibrosis": "pulmonary_fibrosis",
        "interstitial_lung_disease": "pulmonary_fibrosis",
        "ild": "pulmonary_fibrosis",
        "chronic_obstructive_pulmonary_disease": "copd",
        "pe": "pulmonary_embolism",
        "healthy": "normal",
        "no_finding": "normal",
        "no_findings": "normal",
    }
    
    return variations.get(normalized, normalized)


def get_diagnosis_index(diagnosis: str) -> int:
    """Get index for a diagnosis using curated fallback list.
    
    DEPRECATED: Use DataRegistry.get_diagnosis_index() instead for dynamic registries.
    """
    normalized = normalize_diagnosis_name(diagnosis)
    return DIAGNOSIS_TO_INDEX.get(normalized, len(CURATED_DIAGNOSES) - 1)
