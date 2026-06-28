#!/usr/bin/env python3
"""
Main entry point for the CT Scan Analysis Pipeline.

Usage:
    # Anonymization pipeline (report extraction + scan matching)
    python run.py --mode anonymize --pdf_reports_dir /path/to/reports_pdf --reports_output_dir /path/to/reports_txt --dicom_root_dir /path/to/labeled_scans --anonymized_scans_dir /path/to/output_scans

    # Full pipeline (preprocessing + Tier 1 + Tier 2)
    python run.py --mode full --data_dir /path/to/anonymized

    # Preprocessing only
    python run.py --mode preprocess --data_dir /path/to/anonymized --output_dir ./output

    # Tier 1 training (small dataset mode — reuses Tier 2 data)
    python run.py --mode tier1 --tier2_data ./output --output_dir ./output

    # Tier 2 training
    python run.py --mode tier2 --tier2_data ./output --output_dir ./output

    # Inference
    python run.py --mode inference --checkpoint /path/to/checkpoint.pth --input /path/to/dicom_dir

Data directory structure expected (anonymized/):
    anonymized/
    ├── scans/
    │   ├── patient_1/   ← DICOM files (IMG-0001-00001.dcm ...)
    │   ├── patient_2/
    │   └── ...
    └── reports/
        ├── patient_1.txt   ← JSON inside .txt
        ├── patient_2.txt
        └── ...

After preprocessing, output_dir/ will contain:
    output/
    ├── preprocessed/   ← full-coverage case-package directories
    └── reports/        ← enriched .json files (one per patient)
"""

import argparse
import json
import sys
from pathlib import Path
import torch
import logging
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from config import get_tier1_config, get_tier2_config
from utils import setup_logger
from utils.checkpoint import CheckpointManager


def parse_args():
    parser = argparse.ArgumentParser(
        description="CT Scan Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--mode", required=True,
        choices=["anonymize", "full", "preprocess", "tier1", "tier2", "inference", "evaluate"],
    )
    # Data paths
    parser.add_argument("--data_dir", type=str, help="Raw data root (anonymized/)")
    parser.add_argument("--tier1_data", type=str, help="Tier 1 preprocessed dir (diagnosis-named subfolders or flat NPZ)")
    parser.add_argument("--tier1_reports", type=str, help="Enriched report JSON directory required for Tier 1 findings supervision")
    parser.add_argument("--tier2_data", type=str, help="Tier 2 output dir (contains preprocessed/ and reports/)")
    parser.add_argument("--output_dir", type=str, default="./output")
    parser.add_argument("--preprocessed_dir", type=str)
    # Model paths
    parser.add_argument("--tier1_checkpoint", type=str)
    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--input", type=str, help="DICOM dir for inference")
    # Anonymization paths
    parser.add_argument("--pdf_reports_dir", type=str, help="Directory containing source PDF reports")
    parser.add_argument("--reports_output_dir", type=str, help="Directory to write extracted report txt files")
    parser.add_argument("--dicom_root_dir", type=str, help="Directory containing original labeled DICOM folders")
    parser.add_argument("--anonymized_scans_dir", type=str, help="Directory to write anonymized patient scan folders")
    parser.add_argument("--cleanup_originals", action="store_true", help="Delete original PDF/DICOM directories after explicit confirmations")
    # Config
    parser.add_argument("--config", type=str)
    parser.add_argument("--platform", type=str, default="local", choices=["local", "kaggle", "aws"])
    # Training overrides
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--lr", type=float)
    # Hardware
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--mixed_precision", action="store_true")
    # Optimization
    parser.add_argument("--no-optimized", dest="optimized", action="store_false")
    parser.add_argument("--accumulation", type=int, default=1)
    # Knowledge graph / online APIs
    parser.add_argument("--use_online_apis", action="store_true",
                        help="Query HPO (ontology.jax.org) and Monarch Initiative (api.monarchinitiative.org) "
                             "for richer KG mappings. Both are free, no API key required. "
                             "Optionally also queries SNOMED-CT and RadLex if keys are provided.")
    parser.add_argument("--umls_api_key", type=str, default=None,
                        help="Optional UMLS API key for SNOMED-CT (not required — HPO+Monarch are used by default)")
    parser.add_argument("--bioportal_api_key", type=str, default=None,
                        help="Optional BioPortal API key for RadLex (not required — HPO+Monarch are used by default)")
    # Misc
    parser.add_argument("--resume", type=str)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _resolve_device(device_arg: str) -> str:
    if device_arg != "auto":
        return device_arg
    if torch.cuda.is_available():
        return "cuda"
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except AttributeError:
        pass
    return "cpu"


def _wrap_multi_gpu(model, device: str):
    """Wrap model in DataParallel if multiple GPUs are available."""
    if device == "cuda" and torch.cuda.device_count() > 1:
        n = torch.cuda.device_count()
        logger_tmp = logging.getLogger("ct_analysis")
        logger_tmp.info(f"Using DataParallel across {n} GPUs")
        return torch.nn.DataParallel(model)
    return model


def apply_config_file(config, config_path: str):
    """Overlay an explicit YAML config onto platform defaults."""
    if not config_path:
        return config
    with open(config_path, "r", encoding="utf-8") as handle:
        config_data = yaml.safe_load(handle) or {}
    if not isinstance(config_data, dict):
        raise ValueError("--config must contain a YAML object")

    for section in ("data", "model", "tier1", "tier2"):
        values = config_data.get(section, {})
        if values is None:
            continue
        if not isinstance(values, dict):
            raise ValueError(f"--config section {section} must be an object")
        target = getattr(config, section)
        for key, value in values.items():
            if not hasattr(target, key):
                raise ValueError(f"Unknown --config field: {section}.{key}")
            setattr(target, key, value)

    for key, value in config_data.items():
        if key in {"data", "model", "tier1", "tier2"}:
            continue
        if not hasattr(config, key):
            raise ValueError(f"Unknown --config field: {key}")
        setattr(config, key, value)
    return config


# ── Preprocessing ──────────────────────────────────────────────────────────────

def run_preprocessing(args, config, logger):
    """
    Full preprocessing pipeline for the anonymized/ directory structure:
      1. Convert .txt reports → .json (check_and_convert_reports)
      2. For each patient: preprocess DICOM → case package, enrich report with NLP parser
      3. Save enriched reports to output_dir/reports/

    Returns the output_dir Path (which has preprocessed/ and reports/ subdirs).
    """
    from preprocessing import Preprocessor
    from data.report_converter import check_and_convert_reports
    from data.report_nlp_parser import ReportNLPParser
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from threading import local as thread_local

    data_dir = Path(args.data_dir)
    scans_dir = data_dir / "scans"
    raw_reports_dir = data_dir / "reports"

    output_dir = Path(args.output_dir)
    preprocessed_out = output_dir / "preprocessed"
    reports_out = output_dir / "reports"
    preprocessed_out.mkdir(parents=True, exist_ok=True)
    reports_out.mkdir(parents=True, exist_ok=True)

    logger.info(f"Preprocessing data from: {data_dir}")

    # Step 1: Convert .txt reports → .json in output reports dir
    logger.info("Step 1: Converting .txt reports to .json ...")
    converted = check_and_convert_reports(
        reports_dir=str(raw_reports_dir),
        output_dir=str(reports_out),
    )
    logger.info(f"  Converted {converted} report(s)")

    # Step 2: First-pass NLP enrichment to extract diagnoses (uses curated
    # 30-finding fallback — findings will be re-extracted in step 4).
    logger.info("Step 2: First-pass NLP enrichment (extracting diagnoses) ...")
    try:
        nlp_parser = ReportNLPParser(device="auto")
    except Exception as e:
        raise RuntimeError(
            "Report parser initialization failed; refusing to create reports without "
            f"findings supervision: {e}"
        ) from e

    from data.report_schema import validate_structured_report
    for report_path in sorted(reports_out.glob("*.json")):
        with open(report_path, "r", encoding="utf-8") as handle:
            report_data = json.load(handle)
        report_data = nlp_parser.enrich_report_json(report_data)
        validate_structured_report(report_data)
        temp_path = report_path.with_suffix(".json.tmp")
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(report_data, handle, indent=2)
        temp_path.replace(report_path)

    # Step 3: Build DataRegistry from enriched reports. Diagnoses are now
    # populated, so the KG can expand the findings vocabulary dynamically.
    logger.info("Step 3: Building DataRegistry for dynamic findings vocabulary ...")
    from knowledge_graph.data_registry import DataRegistry
    import os

    use_online = getattr(args, "use_online_apis", False) if args else False
    umls_key = (getattr(args, "umls_api_key", None) if args else None) or os.getenv("UMLS_API_KEY")
    bioportal_key = (getattr(args, "bioportal_api_key", None) if args else None) or os.getenv("BIOPORTAL_API_KEY")

    new_registry = DataRegistry()
    new_registry.build_from_data(
        tier1_data_dir=None,
        tier2_data_dir=str(reports_out),
        use_online_apis=use_online,
        umls_api_key=umls_key,
        bioportal_api_key=bioportal_key,
        kg_cache_path=str(Path(config.cache_dir) / "kg_cache"),
    )

    # If resuming from a checkpoint, merge with its registry to keep
    # existing indices stable across incremental batches.
    resume_ckpt = getattr(args, "resume", None) if args else None
    base_registry = None
    if resume_ckpt:
        ckpt = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
        if "registry_state" in ckpt:
            base_registry = DataRegistry.from_dict(ckpt["registry_state"])
            logger.info(
                f"Merging with checkpoint registry: "
                f"{base_registry.num_findings} findings, {base_registry.num_diagnoses} diagnoses"
            )
        del ckpt

    if base_registry:
        registry = base_registry.merge(new_registry)
    else:
        registry = new_registry

    logger.info(
        f"DataRegistry ready: {registry.num_findings} findings, "
        f"{registry.num_diagnoses} diagnoses"
    )

    registry_cache = Path(config.cache_dir) / "data_registry.json"
    registry_cache.parent.mkdir(parents=True, exist_ok=True)
    registry.save(str(registry_cache))

    # Step 4: Second-pass NLP enrichment with registry — re-extract findings
    # using the full dynamic vocabulary from the KG.
    logger.info("Step 4: Re-enriching reports with expanded findings vocabulary ...")
    nlp_parser.set_registry(registry)
    for report_path in sorted(reports_out.glob("*.json")):
        with open(report_path, "r", encoding="utf-8") as handle:
            report_data = json.load(handle)
        # Clear stale finding assertions so enrich_report_json re-extracts
        # with the registry's expanded vocabulary.
        report_data.pop("finding_assertions", None)
        report_data.pop("parser_audit", None)
        report_data = nlp_parser.enrich_report_json(report_data)
        validate_structured_report(report_data)
        temp_path = report_path.with_suffix(".json.tmp")
        with open(temp_path, "w", encoding="utf-8") as handle:
            json.dump(report_data, handle, indent=2)
        temp_path.replace(report_path)

    # Step 5: Preprocess each patient scan + enrich report
    logger.info("Step 5: Preprocessing DICOM scans and enriching reports ...")
    preprocessor_kwargs = dict(
        target_spacing=tuple(config.data.target_spacing),
        target_shape=(
            config.data.num_slices,
            config.data.slice_height,
            config.data.slice_width,
        ),
        radiomics_dim=config.data.radiomics_features_dim,
        extract_radiomics=True,
        report_parser=nlp_parser,
        patch_shape=tuple(config.data.patch_shape),
        patch_overlap=tuple(config.data.patch_overlap),
        input_mode=config.data.input_mode,
    )
    preprocessor = Preprocessor(**preprocessor_kwargs)

    patient_dirs = sorted([d for d in scans_dir.iterdir() if d.is_dir()])
    if not patient_dirs:
        raise ValueError(f"No patient directories found in {scans_dir}")

    workers_requested = max(1, int(getattr(args, "num_workers", 1) or 1))
    is_batch_preprocessing = len(patient_dirs) > 1
    workers_to_use = workers_requested if is_batch_preprocessing else 1
    strict_radiomics_uses_totalseg = (
        config.data.input_mode == "patch_case_package"
        and preprocessor.radiomics_extractor is not None
        and preprocessor.radiomics_extractor.level == 1
    )
    if strict_radiomics_uses_totalseg and workers_to_use > 1:
        logger.info(
            "Strict named-radiomics extraction uses serialized preprocessing "
            "to avoid concurrent TotalSegmentator runs"
        )
        workers_to_use = 1
    if not is_batch_preprocessing and workers_requested > 1:
        logger.info(
            f"Single-case preprocessing detected; forcing workers=1 (requested={workers_requested})"
        )
    logger.info(
        f"Step 3 workers: {workers_to_use} (requested={workers_requested}, batch={is_batch_preprocessing})"
    )

    case_entries = []
    for patient_dir in patient_dirs:
        case_id = patient_dir.name
        preprocessed_path = (
            preprocessed_out / case_id
            if config.data.input_mode == "patch_case_package"
            else preprocessed_out / f"{case_id}.npz"
        )
        case_entries.append((
            case_id,
            patient_dir,
            preprocessed_path,
            reports_out / f"{case_id}.json",
        ))

    thread_state = thread_local()

    def _get_preprocessor() -> Preprocessor:
        pp = getattr(thread_state, "preprocessor", None)
        if pp is None:
            pp = Preprocessor(**preprocessor_kwargs)
            thread_state.preprocessor = pp
        return pp

    def _process_case(entry):
        case_id, patient_dir, npz_out, report_json_out = entry

        # Skip if already done
        from preprocessing.case_package import is_case_package
        completed_preprocessing = (
            is_case_package(npz_out)
            if config.data.input_mode == "patch_case_package"
            else npz_out.is_file()
        )
        if completed_preprocessing and report_json_out.exists():
            return case_id, "skipped", None

        # Find the corresponding report (already converted to .json in reports_out)
        report_path = report_json_out if report_json_out.exists() else None
        if report_path is None:
            # Try raw .txt as fallback
            raw_txt = raw_reports_dir / f"{case_id}.txt"
            report_path = raw_txt if raw_txt.exists() else None

        try:
            worker_preprocessor = _get_preprocessor() if workers_to_use > 1 else preprocessor
            if report_path is not None:
                worker_preprocessor.preprocess_and_save_with_report(
                    dicom_dir=patient_dir,
                    report_path=report_path,
                    output_npz_path=npz_out,
                    output_report_json_path=report_json_out,
                )
            else:
                raise ValueError(
                    f"No approved report found for {case_id}; refusing to create "
                    "an unsupervised training case"
                )
            return case_id, "success", None
        except Exception as exc:
            return case_id, "failed", str(exc)

    success, failed = 0, 0
    if workers_to_use == 1:
        for idx, entry in enumerate(case_entries, start=1):
            case_id, status, err = _process_case(entry)
            if status == "skipped":
                success += 1
                logger.info(f"  Skipping {case_id} (already preprocessed)")
            elif status == "success":
                success += 1
                logger.info(f"  [{success}/{len(case_entries)}] {case_id} done")
            else:
                failed += 1
                logger.error(f"  Failed {case_id}: {err}")
    else:
        with ThreadPoolExecutor(max_workers=workers_to_use) as pool:
            futures = {pool.submit(_process_case, entry): entry[0] for entry in case_entries}
            completed = 0
            for fut in as_completed(futures):
                completed += 1
                case_id, status, err = fut.result()
                if status == "skipped":
                    success += 1
                    logger.info(f"  [{completed}/{len(case_entries)}] Skipping {case_id} (already preprocessed)")
                elif status == "success":
                    success += 1
                    logger.info(f"  [{completed}/{len(case_entries)}] {case_id} done")
                else:
                    failed += 1
                    logger.error(f"  Failed {case_id}: {err}")

    logger.info(f"Preprocessing complete: {success} success, {failed} failed")
    from data.report_schema import write_parser_audit_summary
    audit_summary = write_parser_audit_summary(
        sorted(reports_out.glob("*.json")),
        output_dir / "report_parser_audit.json",
    )
    logger.info(
        "Report parser audit: %s reports, %s unparsed sentences, zero not-mentioned-as-absent",
        audit_summary["reports_seen"],
        audit_summary["unparsed_sentence_count"],
    )
    logger.info(f"Output: {output_dir}")
    return output_dir


# ── Registry build (shared by Tier 1 and Tier 2) ──────────────────────────────

def _build_or_load_registry(config, tier2_data_dir: str, logger, args=None, resume_checkpoint: str = None):
    """Build DataRegistry from Tier 2 reports, or load from cache.

    When resuming from a checkpoint that contains a registry, the checkpoint
    registry is used as the base and merged with any new data so that
    existing indices stay stable.
    """
    from knowledge_graph.data_registry import DataRegistry
    import os

    # If resuming, extract the checkpoint's registry as the stable base
    base_registry = None
    if resume_checkpoint:
        ckpt = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        if "registry_state" in ckpt:
            base_registry = DataRegistry.from_dict(ckpt["registry_state"])
            logger.info(
                f"Loaded base registry from checkpoint: "
                f"{base_registry.num_findings} findings, {base_registry.num_diagnoses} diagnoses"
            )
        del ckpt

    registry_cache = Path(config.cache_dir) / "data_registry.json"
    if registry_cache.exists() and not base_registry:
        logger.info(f"Loading cached DataRegistry from {registry_cache}")
        registry = DataRegistry.load(str(registry_cache))
    else:
        use_online = getattr(args, "use_online_apis", False) if args else False
        umls_key = getattr(args, "umls_api_key", None) if args else None
        bioportal_key = getattr(args, "bioportal_api_key", None) if args else None

        umls_key = umls_key or os.getenv("UMLS_API_KEY")
        bioportal_key = bioportal_key or os.getenv("BIOPORTAL_API_KEY")

        if use_online:
            logger.info("Online KG APIs enabled: HPO (ontology.jax.org) + Monarch (api.monarchinitiative.org) — no key required")
            if umls_key:
                logger.info("  + SNOMED-CT via UMLS (key provided)")
            if bioportal_key:
                logger.info("  + RadLex via BioPortal (key provided)")

        logger.info(
            f"Building DataRegistry (online_apis={use_online}, "
            f"umls={'set' if umls_key else 'not set'}, "
            f"bioportal={'set' if bioportal_key else 'not set'}) ..."
        )
        new_registry = DataRegistry()
        new_registry.build_from_data(
            tier1_data_dir=None,
            tier2_data_dir=tier2_data_dir,
            use_online_apis=use_online,
            umls_api_key=umls_key,
            bioportal_api_key=bioportal_key,
            kg_cache_path=str(Path(config.cache_dir) / "kg_cache"),
        )

        if base_registry:
            # Merge: base keeps its indices, new entries are appended
            registry = base_registry.merge(new_registry)
        else:
            registry = new_registry

        registry.save(str(registry_cache))
        logger.info(f"DataRegistry cached to {registry_cache}")

    logger.info(
        f"DataRegistry: {registry.num_findings} findings, {registry.num_diagnoses} diagnoses"
    )
    _validate_registry_diagnoses(registry)
    return registry


def _validate_registry_diagnoses(registry) -> None:
    """Reject labels that are plainly descriptors or anatomy, not diagnoses."""
    non_diagnostic_tokens = {
        "and",
        "both",
        "mild",
        "moderate",
        "severe",
        "minimal",
        "small",
        "large",
        "left",
        "right",
        "bilateral",
        "lung",
        "lungs",
        "pleura",
        "pleural",
        "mediastinum",
        "mediastinal",
        "pancreas",
        "adrenal",
        "adrenals",
        "supra",
        "renal",
        "renals",
        "liver",
        "spleen",
        "kidney",
        "kidneys",
        "heart",
        "aorta",
    }
    suspicious = []
    for diagnosis in registry.diagnoses:
        tokens = [token for token in str(diagnosis).split("_") if token]
        if diagnosis != "normal" and tokens and all(
            token in non_diagnostic_tokens for token in tokens
        ):
            suspicious.append(diagnosis)
    if suspicious:
        raise ValueError(
            "DataRegistry contains labels that are not diagnoses: "
            f"{sorted(suspicious)}. Correct the enriched report diagnosis fields, "
            "then remove cache/data_registry.json before restarting training."
        )


# ── Tier 1 training ────────────────────────────────────────────────────────────

def _ensure_training_radiomics_normalization(
    config,
    train_dataset,
    sample_path_key: str,
    default_root: Path,
    logger,
) -> None:
    """Fit or validate named-radiomics normalization against the train split."""
    if config.data.input_mode != "patch_case_package":
        return

    from preprocessing import (
        RadiomicsNormalizationArtifact,
        fit_normalization_from_packages,
    )

    package_dirs = [Path(sample[sample_path_key]) for sample in train_dataset.samples]
    expected_ids = tuple(sorted(path.name for path in package_dirs))
    configured_path = config.data.radiomics_normalization_path
    artifact_path = (
        Path(configured_path)
        if configured_path
        else Path(default_root) / "artifacts" / "radiomics_normalization.json"
    )
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    if artifact_path.exists():
        artifact = RadiomicsNormalizationArtifact.load(artifact_path)
        if tuple(artifact.source_package_ids) != expected_ids:
            raise ValueError(
                "Radiomics normalization artifact was fit on a different train split"
            )
        logger.info(f"Using radiomics normalization artifact: {artifact_path}")
    else:
        fit_normalization_from_packages(
            package_dirs,
            artifact_path,
            split_name="train",
        )
        logger.info(
            "Fit radiomics normalization on %d training packages: %s",
            len(package_dirs),
            artifact_path,
        )

    config.data.radiomics_normalization_path = str(artifact_path)
    train_dataset.radiomics_normalization_path = str(artifact_path)


def run_tier1_training(args, config, logger):
    from data import Tier1Dataset, case_package_collate
    from data.augmentation import get_train_transforms, get_val_transforms
    import torch.utils.data

    logger.info("Starting Tier 1 training ...")
    device = _resolve_device(args.device)
    logger.info(f"Device: {device}")

    use_optimized = getattr(args, "optimized", True)

    # ── Resolve data directory ────────────────────────────────────────────────
    tier1_data = getattr(args, "tier1_data", None)
    tier2_data = getattr(args, "tier2_data", None) or args.output_dir

    if tier1_data:
        data_dir = Path(tier1_data)
        tier1_reports = getattr(args, "tier1_reports", None) or config.tier1_reports_dir
        if not tier1_reports:
            raise ValueError(
                "--tier1_reports is required with --tier1_data; Tier 1 no longer "
                "uses diagnosis-derived finding labels"
            )
        reports_dir = Path(tier1_reports)
    else:
        # Small dataset mode: flat NPZ files in output/preprocessed/, reports in output/reports/
        data_dir = Path(tier2_data) / "preprocessed"
        reports_dir = Path(tier2_data) / "reports"
        config.small_dataset_mode = True
        logger.info("Small dataset mode: Tier 1 reuses Tier 2 preprocessed data")

    # ── Build registry ────────────────────────────────────────────────────────
    registry_source = reports_dir if tier1_data else tier2_data
    registry = _build_or_load_registry(
        config, str(registry_source), logger, args=args,
        resume_checkpoint=getattr(args, "resume", None),
    )

    # Populate config dimensions from registry
    config.data.num_findings = registry.num_findings
    config.data.num_diagnoses = registry.num_diagnoses

    if config.data.num_findings == 0 or config.data.num_diagnoses == 0:
        raise RuntimeError(
            "DataRegistry has 0 findings or 0 diagnoses. "
            "Run preprocessing first so reports have NLP-extracted labels."
        )

    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)

    dataset_kwargs = dict(
        registry=registry,
        reports_dir=str(reports_dir) if reports_dir else None,
        expected_input_mode=config.data.input_mode,
        radiomics_normalization_path=config.data.radiomics_normalization_path,
        radiomics_feature_buckets=config.data.radiomics_feature_buckets,
        radiomics_anatomy_buckets=config.data.radiomics_anatomy_buckets,
    )

    train_dataset = Tier1Dataset(
        data_dir=str(data_dir), split="train", transform=train_transform, **dataset_kwargs
    )
    _ensure_training_radiomics_normalization(
        config,
        train_dataset,
        "path",
        Path(args.output_dir),
        logger,
    )
    dataset_kwargs["radiomics_normalization_path"] = (
        config.data.radiomics_normalization_path
    )
    val_dataset = Tier1Dataset(
        data_dir=str(data_dir), split="val", transform=val_transform, **dataset_kwargs
    )
    logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    if len(train_dataset) == 0:
        raise RuntimeError(
            f"No training samples found in {data_dir}. "
            "Check that preprocessing completed successfully."
        )

    batch_size = args.batch_size or config.tier1.batch_size
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=len(train_dataset) >= batch_size,
        collate_fn=case_package_collate,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=case_package_collate,
    )

    if use_optimized:
        from training import create_optimized_tier1_trainer
        trainer = create_optimized_tier1_trainer(config, device=device)
        logger.info("Using OPTIMIZED trainer")
    else:
        from training import create_tier1_trainer
        trainer = create_tier1_trainer(config, device=device)

    trainer.registry = registry

    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from: {args.resume}")

    epochs = args.epochs or config.tier1.epochs

    if (
        use_optimized
        and hasattr(trainer, "fit_with_curriculum")
        and not config.small_dataset_mode
    ):
        try:
            trainer.fit_with_curriculum(
                tier1_loader=train_loader,
                tier2_loader=train_loader,
                val_loader=val_loader,
                loss_fn=None,
                epochs=epochs,
                patience=config.tier1.patience,
            )
        except Exception as e:
            logger.warning(f"Curriculum training failed ({e}), falling back to standard fit")
            trainer.fit(
                train_loader=train_loader, val_loader=val_loader,
                loss_fn=None, epochs=epochs, patience=config.tier1.patience,
            )
    else:
        if use_optimized and config.small_dataset_mode:
            logger.info(
                "Small dataset mode uses one training dataset; skipping adaptive "
                "curriculum because both curriculum loaders would be identical"
            )
        trainer.fit(
            train_loader=train_loader, val_loader=val_loader,
            loss_fn=None, epochs=epochs, patience=config.tier1.patience,
        )

    logger.info(f"Tier 1 complete. Best val loss: {trainer.best_val_loss:.4f}")
    return trainer.checkpoint_dir / "best.pth"


# ── Tier 2 training ────────────────────────────────────────────────────────────

def run_tier2_training(args, config, logger):
    from data import Tier2Dataset, case_package_collate
    from data.augmentation import get_train_transforms, get_val_transforms
    import torch.utils.data

    logger.info("Starting Tier 2 training ...")
    device = _resolve_device(args.device)
    logger.info(f"Device: {device}")

    # Tier 2 data dir: contains preprocessed/ and reports/ subdirs
    tier2_data = getattr(args, "tier2_data", None) or args.output_dir
    data_dir = Path(tier2_data)

    # ── Build registry ────────────────────────────────────────────────────────
    registry = _build_or_load_registry(
        config, tier2_data, logger, args=args,
        resume_checkpoint=getattr(args, "resume", None),
    )
    config.data.num_findings = registry.num_findings
    config.data.num_diagnoses = registry.num_diagnoses

    if config.data.num_findings == 0 or config.data.num_diagnoses == 0:
        raise RuntimeError(
            "DataRegistry has 0 findings or 0 diagnoses. "
            "Run preprocessing first so reports have NLP-extracted labels."
        )

    train_transform = get_train_transforms(config)
    val_transform = get_val_transforms(config)

    # Create tokenizer for report generation - use pretrained medical model
    from transformers import AutoTokenizer
    try:
        # Try BioClinicalBERT (medical domain)
        tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
        logger.info(f"Loaded Bio_ClinicalBERT tokenizer with vocab size: {tokenizer.vocab_size}")
    except Exception as e:
        logger.warning(f"Failed to load Bio_ClinicalBERT: {e}")
        try:
            # Fallback to BERT base
            tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
            logger.info(f"Loaded BERT tokenizer with vocab size: {tokenizer.vocab_size}")
        except Exception as e2:
            logger.error(f"Failed to load any tokenizer: {e2}")
            raise RuntimeError("Could not load tokenizer for report generation")
    config.model.vocab_size = int(tokenizer.vocab_size)
    config.model.pad_token_id = int(tokenizer.pad_token_id)
    config.model.bos_token_id = int(
        tokenizer.bos_token_id
        if tokenizer.bos_token_id is not None
        else tokenizer.cls_token_id
    )
    config.model.eos_token_id = int(
        tokenizer.eos_token_id
        if tokenizer.eos_token_id is not None
        else tokenizer.sep_token_id
    )

    # Tier2Dataset expects data_dir to contain preprocessed/ and reports/ directly
    train_dataset = Tier2Dataset(
        data_dir=str(data_dir), 
        split="train", 
        transform=train_transform, 
        tokenizer=tokenizer,
        max_report_length=config.model.max_report_length,
        registry=registry,
        expected_input_mode=config.data.input_mode,
        radiomics_normalization_path=config.data.radiomics_normalization_path,
        radiomics_feature_buckets=config.data.radiomics_feature_buckets,
        radiomics_anatomy_buckets=config.data.radiomics_anatomy_buckets,
    )
    _ensure_training_radiomics_normalization(
        config,
        train_dataset,
        "npz_path",
        Path(args.output_dir),
        logger,
    )
    val_dataset = Tier2Dataset(
        data_dir=str(data_dir), 
        split="val", 
        transform=val_transform, 
        tokenizer=tokenizer,
        max_report_length=config.model.max_report_length,
        registry=registry,
        expected_input_mode=config.data.input_mode,
        radiomics_normalization_path=config.data.radiomics_normalization_path,
        radiomics_feature_buckets=config.data.radiomics_feature_buckets,
        radiomics_anatomy_buckets=config.data.radiomics_anatomy_buckets,
    )
    logger.info(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    if len(train_dataset) == 0:
        raise RuntimeError(
            f"No Tier 2 training samples found in {data_dir}. "
            "Ensure preprocessed/ and reports/ subdirs exist with matching case IDs."
        )

    batch_size = args.batch_size or config.tier2.batch_size
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
        drop_last=len(train_dataset) >= batch_size,
        collate_fn=case_package_collate,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
        collate_fn=case_package_collate,
    )

    # Find Tier 1 checkpoint
    tier1_checkpoint = getattr(args, "tier1_checkpoint", None)
    if not tier1_checkpoint:
        candidate = Path(config.checkpoint_dir) / "tier1" / "best.pth"
        if candidate.exists():
            tier1_checkpoint = str(candidate)
            logger.info(f"Auto-detected Tier 1 checkpoint: {tier1_checkpoint}")
        else:
            logger.warning("No Tier 1 checkpoint found — Tier 2 will train from scratch")

    from training import create_tier2_trainer
    trainer = create_tier2_trainer(config, tier1_checkpoint=tier1_checkpoint, device=device)
    trainer.registry = registry
    trainer.tokenizer = tokenizer
    
    # Store tokenizer name for inference
    if hasattr(tokenizer, 'name_or_path'):
        trainer.tokenizer_name = tokenizer.name_or_path
    elif hasattr(tokenizer, 'init_kwargs') and 'name_or_path' in tokenizer.init_kwargs:
        trainer.tokenizer_name = tokenizer.init_kwargs['name_or_path']
    else:
        trainer.tokenizer_name = "emilyalsentzer/Bio_ClinicalBERT"  # Default
    logger.info(f"Tokenizer name for checkpoint: {trainer.tokenizer_name}")

    if args.resume:
        trainer.load_checkpoint(args.resume)
        logger.info(f"Resumed from: {args.resume}")

    epochs = args.epochs or config.tier2.epochs
    trainer.fit(
        train_loader=train_loader, val_loader=val_loader,
        loss_fn=None, epochs=epochs, patience=config.tier2.patience,
    )

    logger.info(f"Tier 2 complete. Best val loss: {trainer.best_val_loss:.4f}")
    return trainer.checkpoint_dir / "best.pth"


# ── Inference ──────────────────────────────────────────────────────────────────

def run_inference(args, config, logger):
    from inference import load_model_for_inference

    device = _resolve_device(args.device)

    checkpoint_path = args.checkpoint
    if not checkpoint_path:
        for subdir in ["tier2", "tier1"]:
            candidate = Path(args.output_dir) / "checkpoints" / subdir / "best.pth"
            if candidate.exists():
                checkpoint_path = str(candidate)
                break

    if not checkpoint_path:
        raise ValueError("No checkpoint found. Specify --checkpoint")

    predictor = load_model_for_inference(
        checkpoint_path=checkpoint_path,
        config=config,
        include_report_generator=True,
        device=device,
    )

    if not args.input:
        raise ValueError("Specify --input for inference")

    results = predictor.predict_from_dicom(args.input)

    logger.info("=" * 50)
    logger.info("INFERENCE RESULTS")
    logger.info("=" * 50)
    logger.info(f"Diagnosis:  {results['predicted_diagnosis']}")
    logger.info(f"Confidence: {results['diagnosis_confidence']:.2%}")
    logger.info("Findings:")
    for f in results.get("predicted_findings", []):
        logger.info(f"  - {f}")
    for opinion in results.get("opinion", []):
        logger.info(
            "Opinion %s (%.2f): %s [support: %s]",
            opinion["rank"],
            opinion["confidence"],
            opinion["text"],
            ", ".join(opinion["supporting_finding_ids"]) or "none",
        )
    visualization = results.get("finding_visualizations", {})
    logger.info("Finding visualizations: %s", visualization.get("status", "not requested"))
    for item in visualization.get("items", []):
        logger.info(
            "  - %s: %s%s",
            item.get("finding_id"),
            item.get("status"),
            f" ({item['manifest_path']})" if item.get("manifest_path") else "",
        )

    return results


def run_anonymization(args, logger):
    from anonymization.organizeScansAndReports import run_pipeline

    required = {
        "--pdf_reports_dir": args.pdf_reports_dir,
        "--reports_output_dir": args.reports_output_dir,
        "--dicom_root_dir": args.dicom_root_dir,
        "--anonymized_scans_dir": args.anonymized_scans_dir,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(f"Missing required anonymization args: {', '.join(missing)}")

    logger.info("Running anonymization pipeline ...")
    run_pipeline(
        pdf_path=args.pdf_reports_dir,
        reports_output_path=args.reports_output_dir,
        dicom_root_dir=args.dicom_root_dir,
        output_base_dir=args.anonymized_scans_dir,
        cleanup=args.cleanup_originals,
    )
    logger.info("Anonymization pipeline completed.")


# ── Full pipeline ──────────────────────────────────────────────────────────────

def run_full_pipeline(args, config, logger):
    logger.info("Running full pipeline ...")

    # Detect small dataset mode (no separate --tier1_data)
    if not getattr(args, "tier1_data", None):
        config.small_dataset_mode = True
        logger.info(
            "Small dataset mode: Tier 1 will reuse Tier 2 preprocessed data with KG soft labels"
        )

    # 1. Preprocess
    if args.data_dir:
        output_dir = run_preprocessing(args, config, logger)
        # Point tier2_data at the output so Tier 1 and Tier 2 can find it
        args.tier2_data = str(output_dir)
    elif not getattr(args, "tier2_data", None):
        raise ValueError("Provide --data_dir (raw data) or --tier2_data (already preprocessed)")

    # 2. Tier 1
    tier1_checkpoint = run_tier1_training(args, config, logger)
    args.tier1_checkpoint = str(tier1_checkpoint)

    # 3. Tier 2
    tier2_checkpoint = run_tier2_training(args, config, logger)

    logger.info("=" * 50)
    logger.info("FULL PIPELINE COMPLETE")
    logger.info(f"Tier 1 checkpoint: {tier1_checkpoint}")
    logger.info(f"Tier 2 checkpoint: {tier2_checkpoint}")
    return tier2_checkpoint


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    log_dir = Path(args.output_dir) / "logs"
    logger = setup_logger(
        name="ct_analysis",
        log_dir=str(log_dir),
        level=logging.DEBUG if args.verbose else logging.INFO,
    )
    logger.info(f"CT Scan Analysis Pipeline — mode: {args.mode}")
    logger.info(f"Args: {vars(args)}")

    set_seed(args.seed)

    # Load config — platform-aware
    if args.platform == "kaggle":
        from config import get_tier1_kaggle_config, get_tier2_kaggle_config
        if args.mode in ["anonymize", "tier1", "full", "preprocess"]:
            config = get_tier1_kaggle_config()
        else:
            config = get_tier2_kaggle_config()
        # On free tier (single T4), halve the batch sizes to avoid OOM
        if torch.cuda.device_count() < 2:
            config.tier1.batch_size = 4
            config.tier2.batch_size = 2
            logger.info("Using Kaggle config (single T4, mixed precision, batch_size=4/2)")
            # Force single-threaded data loading to avoid multiprocessing OOM
            # when TotalSegmentator also spawns workers
            args.num_workers = 0
        else:
            logger.info("Using Kaggle config (dual T4, mixed precision, batch_size=8/4)")
    elif args.platform == "aws":
        from config import get_tier1_aws_config, get_tier2_aws_config
        if args.mode in ["anonymize", "tier1", "full", "preprocess"]:
            config = get_tier1_aws_config()
        else:
            config = get_tier2_aws_config()
    else:
        if args.mode in ["anonymize", "tier1", "full", "preprocess"]:
            config = get_tier1_config()
        else:
            config = get_tier2_config()

    config = apply_config_file(config, args.config)
    if args.config:
        logger.info(f"Loaded config overrides from: {args.config}")

    # Apply CLI overrides
    config.output_dir = args.output_dir
    config.checkpoint_dir = str(Path(args.output_dir) / "checkpoints")
    config.log_dir = str(Path(args.output_dir) / "logs")
    config.cache_dir = str(Path(args.output_dir) / "cache")

    Path(config.output_dir).mkdir(parents=True, exist_ok=True)
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.cache_dir).mkdir(parents=True, exist_ok=True)
    logger.info(
        "Effective training config: input_mode=%s, batch_size=%s, mixed_precision=%s, "
        "patch_shape=%s, patch_group_size=%s",
        config.data.input_mode,
        args.batch_size or (
            config.tier2.batch_size if args.mode == "tier2" else config.tier1.batch_size
        ),
        config.mixed_precision,
        config.data.patch_shape,
        config.model.patch_processing_group_size,
    )

    try:
        if args.mode == "anonymize":
            run_anonymization(args, logger)
        elif args.mode == "preprocess":
            run_preprocessing(args, config, logger)
        elif args.mode == "tier1":
            run_tier1_training(args, config, logger)
        elif args.mode == "tier2":
            run_tier2_training(args, config, logger)
        elif args.mode == "inference":
            run_inference(args, config, logger)
        elif args.mode == "full":
            run_full_pipeline(args, config, logger)
        elif args.mode == "evaluate":
            logger.error("Evaluate mode not yet implemented")
            sys.exit(1)

        logger.info("Pipeline completed successfully.")

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
