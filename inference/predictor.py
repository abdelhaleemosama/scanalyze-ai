"""Inference predictor for deployment."""

import hashlib
import torch
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
import numpy as np
import logging

_RUNTIME_NAMESPACE = bool(
    __package__ and __package__.startswith("scanalyze_ai_runtime.")
)
if _RUNTIME_NAMESPACE:
    from ..models import (
        DiagnosisReasoner,
        FeatureExtractor,
        FindingClassifier,
        FindingsGenerator,
        FindingsOnlyOpinionPipeline,
        IndependentConfidenceCalibrator,
        ReportGenerator,
        validate_opinion_contract,
        validate_opinion_tokenizer,
    )
    from ..preprocessing import Preprocessor
    from ..preprocessing.radiomics_schema import (
        resolve_radiomics_normalization_path,
        validate_radiomics_model_contract,
    )
    from ..knowledge_graph import TARGET_FINDINGS, TARGET_DIAGNOSES
    from ..knowledge_graph.data_registry import DataRegistry
else:
    from models import (
        DiagnosisReasoner,
        FeatureExtractor,
        FindingClassifier,
        FindingsGenerator,
        FindingsOnlyOpinionPipeline,
        IndependentConfidenceCalibrator,
        ReportGenerator,
        validate_opinion_contract,
        validate_opinion_tokenizer,
    )
    from preprocessing import Preprocessor
    from preprocessing.radiomics_schema import (
        resolve_radiomics_normalization_path,
        validate_radiomics_model_contract,
    )
    from knowledge_graph import TARGET_FINDINGS, TARGET_DIAGNOSES
    from knowledge_graph.data_registry import DataRegistry
from .explainability import AttributionThresholdPolicy, FindingVisualizationService

try:
    from transformers import AutoTokenizer
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False
    if _RUNTIME_NAMESPACE:
        from ..data.tokenizer import ReportTokenizer
    else:
        from data.tokenizer import ReportTokenizer

logger = logging.getLogger(__name__)

STRICT_SERVING_CHECKPOINT_FIELDS = {
    "config",
    "feature_extractor_state_dict",
    "finding_classifier_state_dict",
    "diagnosis_reasoner_state_dict",
    "opinion_candidate_generator_state_dict",
    "opinion_contract",
    "pretrained_initialization",
    "model_input_mode",
    "patch_shape",
    "patch_overlap",
    "radiomics_contract",
    "registry_state",
    "tokenizer_name",
}
STRICT_SERVING_CONFIG_FIELDS = {
    "data": {
        "input_mode",
        "num_slices",
        "slice_height",
        "slice_width",
        "lung_window_center",
        "lung_window_width",
        "mediastinum_window_center",
        "mediastinum_window_width",
        "target_spacing",
        "radiomics_features_dim",
        "radiomics_feature_buckets",
        "radiomics_anatomy_buckets",
        "max_series_count",
        "patch_shape",
        "patch_overlap",
    },
    "model": {
        "backbone",
        "patch_processing_group_size",
        "cnn_feature_dim",
        "radiomics_hidden_dim",
        "radiomics_output_dim",
        "radiomics_ablation_mode",
        "fused_feature_dim",
        "finding_hidden_dims",
        "diagnosis_hidden_dims",
        "findings_encoder_layers",
        "decoder_layers",
        "decoder_heads",
        "decoder_dim",
        "decoder_ff_dim",
        "max_report_length",
        "visualization_seed_threshold",
        "visualization_continuation_threshold",
        "visualization_min_region_voxels",
    },
    "tier2": {
        "opinion_candidate_count",
        "opinion_diversity_penalty",
        "opinion_min_candidates",
        "opinion_max_candidates",
        "opinion_duplicate_similarity",
        "opinion_present_threshold",
        "opinion_uncertain_threshold",
        "opinion_calibration_temperature",
        "opinion_calibration_bias",
    },
}


def _runtime_input_mode(checkpoint_input_mode: str) -> str:
    """Map checkpoint lineage names to supported preprocessing runtime modes."""
    if checkpoint_input_mode == "patch_case_package":
        return checkpoint_input_mode
    if checkpoint_input_mode in {"legacy_npz", "multi_series"}:
        return "legacy_npz"
    raise ValueError(f"Unsupported checkpoint model_input_mode: {checkpoint_input_mode}")


def _validate_strict_serving_checkpoint(
    checkpoint: Mapping[str, Any],
    config: Any,
) -> None:
    """Reject release checkpoints that require defaults or partial model loading."""
    missing = sorted(STRICT_SERVING_CHECKPOINT_FIELDS - set(checkpoint))
    if missing:
        raise ValueError(
            f"Strict serving checkpoint is missing required fields: {missing}"
        )
    if not isinstance(checkpoint.get("config"), Mapping):
        raise ValueError("Strict serving checkpoint config must be an object")
    if not hasattr(config, "to_dict"):
        raise ValueError("Strict serving requires an effective runtime config")

    runtime_config = config.to_dict()
    mismatches = {}
    for section, fields in STRICT_SERVING_CONFIG_FIELDS.items():
        checkpoint_section = checkpoint["config"].get(section, {})
        runtime_section = runtime_config.get(section, {})
        if not isinstance(checkpoint_section, Mapping) or not isinstance(
            runtime_section,
            Mapping,
        ):
            mismatches[section] = "missing configuration section"
            continue
        field_mismatches = {
            field: {
                "checkpoint": checkpoint_section.get(field),
                "runtime": runtime_section.get(field),
            }
            for field in sorted(fields)
            if checkpoint_section.get(field) != runtime_section.get(field)
        }
        if field_mismatches:
            mismatches[section] = field_mismatches
    if mismatches:
        raise ValueError(
            f"Strict serving checkpoint/runtime config mismatch: {mismatches}"
        )
    if checkpoint["model_input_mode"] != config.data.input_mode:
        raise ValueError("Strict serving checkpoint input mode does not match config")
    if list(checkpoint["patch_shape"]) != list(config.data.patch_shape):
        raise ValueError("Strict serving checkpoint patch shape does not match config")
    if list(checkpoint["patch_overlap"]) != list(config.data.patch_overlap):
        raise ValueError("Strict serving checkpoint patch overlap does not match config")


class Predictor:
    """
    End-to-end predictor for CT scan analysis.
    Handles preprocessing, inference, and postprocessing.
    """
    
    def __init__(
        self,
        feature_extractor: FeatureExtractor,
        finding_classifier: FindingClassifier,
        diagnosis_reasoner: DiagnosisReasoner,
        report_generator: Optional[ReportGenerator] = None,
        preprocessor: Optional[Preprocessor] = None,
        tokenizer = None,
        registry: Optional[DataRegistry] = None,
        device: str = 'cuda',
        finding_threshold: float = 0.5,
        radiomics_normalization_path: Optional[str] = None,
        radiomics_feature_buckets: int = 8192,
        radiomics_anatomy_buckets: int = 512,
        opinion_candidate_count: int = 8,
        opinion_min_candidates: int = 2,
        opinion_max_candidates: int = 4,
        opinion_duplicate_similarity: float = 0.8,
        opinion_uncertain_threshold: float = 0.35,
        opinion_calibration_temperature: float = 1.0,
        opinion_calibration_bias: float = 0.0,
        opinion_calibration_source_split: str = "unfitted",
        visualization_cache_dir: Optional[str] = None,
        visualization_model_version: str = "unknown",
        visualization_source_release: Optional[str] = None,
        visualization_seed_threshold: float = 0.7,
        visualization_continuation_threshold: float = 0.35,
        visualization_min_region_voxels: int = 8,
        visualization_cleanup_days: int = 30,
    ):
        """
        Initialize predictor.
        
        Args:
            feature_extractor: Feature extraction model
            finding_classifier: Finding classification model
            diagnosis_reasoner: Diagnosis reasoning model
            report_generator: Report generation model (optional)
            preprocessor: Data preprocessor (optional)
            tokenizer: Report tokenizer (optional)
            registry: DataRegistry with dynamic findings/diagnoses (preferred)
            device: Device to use
            finding_threshold: Threshold for finding predictions
        """
        self.device = device
        self.finding_threshold = finding_threshold
        self.radiomics_normalization_path = radiomics_normalization_path
        self.radiomics_feature_buckets = radiomics_feature_buckets
        self.radiomics_anatomy_buckets = radiomics_anatomy_buckets
        self.opinion_candidate_count = opinion_candidate_count
        
        # Models
        self.feature_extractor = feature_extractor.to(device).eval()
        self.finding_classifier = finding_classifier.to(device).eval()
        self.diagnosis_reasoner = diagnosis_reasoner.to(device).eval()
        self.report_generator = report_generator.to(device).eval() if report_generator else None
        
        # Preprocessor
        self.preprocessor = preprocessor
        
        # Tokenizer
        self.tokenizer = tokenizer
        
        # Labels — prefer registry, fall back to legacy hardcoded lists
        self.registry = registry
        if registry is not None:
            self.finding_names = registry.findings
            self.diagnosis_names = registry.diagnoses
        else:
            self.finding_names = TARGET_FINDINGS
            self.diagnosis_names = TARGET_DIAGNOSES
        self.findings_generator = FindingsGenerator(
            present_threshold=finding_threshold,
            uncertain_threshold=opinion_uncertain_threshold,
        )
        calibrator = IndependentConfidenceCalibrator(
            temperature=opinion_calibration_temperature,
            bias=opinion_calibration_bias,
            source_split=opinion_calibration_source_split,
        )
        self.opinion_pipeline = FindingsOnlyOpinionPipeline(
            known_findings=self.finding_names,
            calibrator=calibrator,
            min_candidates=opinion_min_candidates,
            max_candidates=opinion_max_candidates,
            duplicate_similarity=opinion_duplicate_similarity,
        )
        self.visualization_service = (
            FindingVisualizationService(
                feature_extractor=self.feature_extractor,
                finding_classifier=self.finding_classifier,
                cache_dir=Path(visualization_cache_dir),
                model_version=visualization_model_version,
                source_release=visualization_source_release,
                device=device,
                policy=AttributionThresholdPolicy(
                    seed_threshold=visualization_seed_threshold,
                    continuation_threshold=visualization_continuation_threshold,
                    min_region_voxels=visualization_min_region_voxels,
                ),
                cleanup_after_days=visualization_cleanup_days,
            )
            if visualization_cache_dir
            else None
        )

    def _tokenize_findings(self, findings_text: str, max_length: int):
        if hasattr(self.tokenizer, "__call__"):
            encoded = self.tokenizer(
                findings_text,
                max_length=max_length,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            return (
                encoded["input_ids"].to(self.device),
                encoded["attention_mask"].to(self.device),
            )
        encoded = self.tokenizer.encode(findings_text, max_length=max_length)
        return (
            torch.as_tensor(encoded["input_ids"], dtype=torch.long, device=self.device).unsqueeze(0),
            torch.as_tensor(encoded["attention_mask"], dtype=torch.long, device=self.device).unsqueeze(0),
        )

    def _decode_candidate(self, token_ids: torch.Tensor) -> str:
        values = token_ids.detach().cpu().tolist()
        try:
            return self.tokenizer.decode(values, skip_special_tokens=True).strip()
        except TypeError:
            return self.tokenizer.decode(np.asarray(values)).strip()
    
    @torch.no_grad()
    def predict(
        self,
        lung_window: torch.Tensor,
        mediastinum_window: torch.Tensor,
        radiomics: Optional[torch.Tensor] = None,
        series_mask: Optional[torch.Tensor] = None,
        patch_series_index: Optional[torch.Tensor] = None,
        patch_mask: Optional[torch.Tensor] = None,
        patch_references: Optional[List] = None,
        radiomics_feature_ids: Optional[torch.Tensor] = None,
        radiomics_anatomy_ids: Optional[torch.Tensor] = None,
        radiomics_values: Optional[torch.Tensor] = None,
        radiomics_availability: Optional[torch.Tensor] = None,
        radiomics_quality: Optional[torch.Tensor] = None,
        radiomics_mask: Optional[torch.Tensor] = None,
        generate_report: bool = True,
        num_beams: int = 5,
        max_report_length: int = 512,
    ) -> Dict[str, Union[np.ndarray, str, List[str]]]:
        """
        Run inference on preprocessed data.
        
        Args:
            lung_window: Lung window CT volume (B, 1, D, H, W)
            mediastinum_window: Mediastinum window CT volume (B, 1, D, H, W)
            radiomics: Radiomics features (B, F) or (B, S, F)
            series_mask: Optional valid-series mask (B, S)
            generate_report: Whether to generate report
            num_beams: Beam size for report generation
            max_report_length: Maximum report length
            
        Returns:
            Dictionary with predictions
        """
        # Move to device
        lung_window = lung_window.to(self.device)
        mediastinum_window = mediastinum_window.to(self.device)
        if radiomics is not None:
            radiomics = radiomics.to(self.device)
        if series_mask is not None:
            series_mask = series_mask.to(self.device)
        if patch_series_index is not None:
            patch_series_index = patch_series_index.to(self.device)
        if patch_mask is not None:
            patch_mask = patch_mask.to(self.device)
        named_tensors = [
            radiomics_feature_ids,
            radiomics_anatomy_ids,
            radiomics_values,
            radiomics_availability,
            radiomics_quality,
            radiomics_mask,
        ]
        named_tensors = [
            tensor.to(self.device) if tensor is not None else None
            for tensor in named_tensors
        ]

        # Feature extraction
        features = self.feature_extractor(
            lung_window,
            mediastinum_window,
            radiomics,
            series_mask,
            patch_series_index=patch_series_index,
            patch_mask=patch_mask,
            radiomics_feature_ids=named_tensors[0],
            radiomics_anatomy_ids=named_tensors[1],
            radiomics_values=named_tensors[2],
            radiomics_availability=named_tensors[3],
            radiomics_quality=named_tensors[4],
            radiomics_mask=named_tensors[5],
        )
        
        # Finding classification
        finding_logits = self.finding_classifier(features)
        finding_probs = torch.sigmoid(finding_logits)
        
        # Diagnosis prediction
        diagnosis_logits = self.diagnosis_reasoner(finding_probs)
        diagnosis_probs = torch.softmax(diagnosis_logits, dim=1)
        
        # Binary finding predictions
        finding_preds = (finding_probs > self.finding_threshold).float()
        
        # Top diagnosis
        diagnosis_idx = diagnosis_probs.argmax(dim=1)
        
        results = {
            'finding_probs': finding_probs.cpu().numpy(),
            'finding_preds': finding_preds.cpu().numpy(),
            'diagnosis_probs': diagnosis_probs.cpu().numpy(),
            'diagnosis_idx': diagnosis_idx.cpu().numpy(),
            'features': features.cpu().numpy(),
            'finding_logits': finding_logits.cpu().numpy(),
        }
        if getattr(self.feature_extractor, 'last_series_attention', None) is not None:
            results['series_attention_weights'] = (
                self.feature_extractor.last_series_attention.cpu().numpy()
            )
        if getattr(self.feature_extractor, 'last_patch_attention', None) is not None:
            results['patch_attention_weights'] = (
                self.feature_extractor.last_patch_attention.cpu().numpy()
            )
            results['patch_references'] = patch_references or []
        
        # Add human-readable labels
        results['predicted_findings'] = self._decode_findings(finding_preds[0].cpu().numpy())
        results['predicted_diagnosis'] = self.diagnosis_names[diagnosis_idx[0].item()]
        results['diagnosis_confidence'] = diagnosis_probs[0, diagnosis_idx[0]].item()
        findings = self.findings_generator.from_probabilities(
            self.finding_names,
            finding_probs[0].detach().cpu().tolist(),
        )
        results["findings"] = findings
        
        # Generate and rank opinions from the findings boundary only.
        if generate_report and self.report_generator is not None and self.tokenizer is not None:
            findings_ids, findings_mask = self._tokenize_findings(
                findings["text"],
                max_report_length,
            )
            candidate_ids, raw_scores = self.report_generator.generate_candidates(
                findings_ids,
                findings_mask=findings_mask,
                max_length=max_report_length,
                candidate_count=max(self.opinion_candidate_count, num_beams, 5),
            )
            candidates = [
                {
                    "text": self._decode_candidate(token_ids),
                    "raw_score": float(raw_score),
                }
                for token_ids, raw_score in zip(candidate_ids[0], raw_scores[0])
            ]
            opinion_output = self.opinion_pipeline.build_output(findings, candidates)
            results["findings"] = opinion_output["findings"]
            opinion = opinion_output["opinion"]

            # If the text pipeline couldn't verify any candidates, fall back to the
            # classification head probabilities so callers always get ranked diagnoses.
            if (
                len(opinion) == 1
                and opinion[0].get("status") == "insufficient_evidence"
                and self.diagnosis_names
            ):
                present_finding_ids = [
                    item["finding_id"]
                    for item in results.get("findings", {}).get("items", [])
                    if item.get("assertion") in ("present", "uncertain")
                ]
                diag_probs_list = diagnosis_probs[0].detach().cpu().tolist()
                ranked = list(sorted(
                    zip(self.diagnosis_names, diag_probs_list),
                    key=lambda x: x[1],
                    reverse=True,
                ))
                # Always include top 2 to satisfy the ≥2 opinion contract; add more if ≥0.5%
                top_2 = ranked[:2]
                extra = [(n, p) for n, p in ranked[2:4] if p >= 0.005]
                candidates_for_fallback = top_2 + extra
                fallback = [
                    {
                        "rank": rank,
                        "text": name.replace("_", " ").title(),
                        "confidence": float(prob),
                        "supporting_finding_ids": present_finding_ids,
                        "status": "classification_fallback",
                    }
                    for rank, (name, prob) in enumerate(candidates_for_fallback, start=1)
                ]
                if fallback:
                    opinion = fallback

            results["opinion"] = opinion

        return results
    
    def predict_from_dicom(
        self,
        dicom_dir: str,
        generate_report: bool = True,
        generate_visualizations: bool = True,
    ) -> Dict[str, Union[np.ndarray, str, List[str]]]:
        """
        Run inference on DICOM directory.
        
        Args:
            dicom_dir: Path to DICOM directory
            generate_report: Whether to generate report
            
        Returns:
            Dictionary with predictions
        """
        if self.preprocessor is None:
            raise ValueError("Preprocessor not available")

        if self.preprocessor.input_mode == "patch_case_package":
            from tempfile import TemporaryDirectory

            with TemporaryDirectory(prefix="scanalyze-inference-") as temp_dir:
                package_dir = Path(temp_dir) / Path(dicom_dir).name
                self.preprocessor.preprocess_case_package(dicom_dir, package_dir)
                return self.predict_from_case_package(
                    str(package_dir),
                    generate_report=generate_report,
                    generate_visualizations=generate_visualizations,
                    visualization_async=False,
                )
        
        # Preprocess
        preprocessed = self.preprocessor.preprocess_case(dicom_dir)
        
        if preprocessed is None:
            raise ValueError(f"Failed to preprocess: {dicom_dir}")
        
        # Convert to tensors and add batch dimension
        if 'lung_window_series' in preprocessed and getattr(self.feature_extractor, 'enable_multiseries', True):
            lung_window = torch.tensor(preprocessed['lung_window_series']).float().unsqueeze(0)
            mediastinum_window = torch.tensor(preprocessed['mediastinum_window_series']).float().unsqueeze(0)
            radiomics = torch.tensor(preprocessed['radiomics_series']).float().unsqueeze(0)
            series_mask = torch.tensor(preprocessed['series_mask']).float().unsqueeze(0)
        else:
            lung_window = torch.tensor(preprocessed['lung_window']).float().unsqueeze(0).unsqueeze(0)
            mediastinum_window = torch.tensor(preprocessed['mediastinum_window']).float().unsqueeze(0).unsqueeze(0)
            radiomics = torch.tensor(preprocessed['radiomics']).float().unsqueeze(0)
            series_mask = None

        return self.predict(
            lung_window,
            mediastinum_window,
            radiomics,
            series_mask=series_mask,
            generate_report=generate_report,
        )

    def predict_from_case_package(
        self,
        package_dir: str,
        generate_report: bool = True,
        generate_visualizations: bool = True,
        visualization_async: bool = False,
    ) -> Dict[str, Union[np.ndarray, str, List[str]]]:
        """Run inference from a completed full-coverage case package."""
        if _RUNTIME_NAMESPACE:
            from ..preprocessing.case_package import PatchCasePackageReader
        else:
            from preprocessing.case_package import PatchCasePackageReader

        reader = PatchCasePackageReader(
            Path(package_dir),
            normalization_artifact_path=self.radiomics_normalization_path,
            feature_buckets=self.radiomics_feature_buckets,
            anatomy_buckets=self.radiomics_anatomy_buckets,
        )
        model_input = reader.read_all_model_inputs()
        model_tensors = {
            "lung_window": torch.from_numpy(model_input["lung_window"]).unsqueeze(0),
            "mediastinum_window": torch.from_numpy(
                model_input["mediastinum_window"]
            ).unsqueeze(0),
            "series_mask": torch.from_numpy(model_input["series_mask"]).unsqueeze(0),
            "patch_series_index": torch.from_numpy(
                model_input["patch_series_index"]
            ).unsqueeze(0),
            "patch_mask": torch.from_numpy(model_input["patch_mask"]).unsqueeze(0),
            "radiomics_feature_ids": torch.from_numpy(
                model_input["radiomics_feature_ids"]
            ).unsqueeze(0),
            "radiomics_anatomy_ids": torch.from_numpy(
                model_input["radiomics_anatomy_ids"]
            ).unsqueeze(0),
            "radiomics_values": torch.from_numpy(
                model_input["radiomics_values"]
            ).unsqueeze(0),
            "radiomics_availability": torch.from_numpy(
                model_input["radiomics_availability"]
            ).unsqueeze(0),
            "radiomics_quality": torch.from_numpy(
                model_input["radiomics_quality"]
            ).unsqueeze(0),
            "radiomics_mask": torch.from_numpy(
                model_input["radiomics_mask"]
            ).unsqueeze(0),
        }
        results = self.predict(
            model_tensors["lung_window"],
            model_tensors["mediastinum_window"],
            None,
            series_mask=model_tensors["series_mask"],
            patch_series_index=model_tensors["patch_series_index"],
            patch_mask=model_tensors["patch_mask"],
            patch_references=model_input["patch_references"],
            radiomics_feature_ids=model_tensors["radiomics_feature_ids"],
            radiomics_anatomy_ids=model_tensors["radiomics_anatomy_ids"],
            radiomics_values=model_tensors["radiomics_values"],
            radiomics_availability=model_tensors["radiomics_availability"],
            radiomics_quality=model_tensors["radiomics_quality"],
            radiomics_mask=model_tensors["radiomics_mask"],
            generate_report=generate_report,
        )
        case_manifest = model_input["case_manifest"]
        results["input_contract"] = {
            "input_mode": "patch_case_package",
            "case_package_schema": case_manifest["schema_name"],
            "case_package_version": case_manifest["schema_version"],
            "case_id": case_manifest["case_id"],
            "accepted_series_count": case_manifest["accepted_series_count"],
            "patch_count": case_manifest["patch_count"],
            "radiomics_contract": case_manifest["radiomics_contract"],
            "radiomics_audit": model_input["radiomics_audit"],
        }
        if not generate_visualizations:
            results["finding_visualizations"] = {
                "status": "disabled",
                "items": [],
            }
            return results
        if self.visualization_service is None:
            results["finding_visualizations"] = {
                "status": "unavailable",
                "items": [],
                "error": "Finding visualization service is not configured",
            }
            return results
        arguments = {
            "model_tensors": model_tensors,
            "patch_references": model_input["patch_references"],
            "case_manifest": model_input["case_manifest"],
            "findings": results["findings"]["items"],
            "finding_names": self.finding_names,
            "patch_shape": reader.patch_shape,
        }
        return self._attach_finding_visualizations(
            results,
            arguments,
            visualization_async=visualization_async,
        )

    def _attach_finding_visualizations(
        self,
        results: Dict,
        arguments: Dict,
        visualization_async: bool = False,
    ) -> Dict:
        """Attach visualization references without allowing failures to alter text output."""
        try:
            items = (
                self.visualization_service.submit_case(**arguments)
                if visualization_async
                else self.visualization_service.generate_case(**arguments)
            )
            completed_status = (
                "complete"
                if all(item.get("status") == "complete" for item in items)
                else "completed_with_failures"
            )
            results["finding_visualizations"] = {
                "status": "queued" if visualization_async else completed_status,
                "items": items,
            }
        except Exception as exc:
            logger.exception("Finding visualization failed without affecting text inference")
            results["finding_visualizations"] = {
                "status": "failed",
                "items": [],
                "error": str(exc),
            }
        return results
    
    def _decode_findings(self, finding_preds: np.ndarray) -> List[str]:
        """Decode finding predictions to names."""
        return [
            self.finding_names[i]
            for i in range(len(finding_preds))
            if finding_preds[i] > 0.5
        ]
    
    def get_finding_confidence(self, finding_probs: np.ndarray) -> Dict[str, float]:
        """Get confidence scores for each finding."""
        return {
            name: float(prob)
            for name, prob in zip(self.finding_names, finding_probs)
        }
    
    def get_diagnosis_ranking(
        self,
        diagnosis_probs: np.ndarray,
        top_k: int = 5,
    ) -> List[Tuple[str, float]]:
        """Get top-k diagnosis predictions with confidence."""
        sorted_idx = np.argsort(diagnosis_probs)[::-1][:top_k]
        return [
            (self.diagnosis_names[idx], float(diagnosis_probs[idx]))
            for idx in sorted_idx
        ]


def load_model_for_inference(
    checkpoint_path: str,
    config,
    include_report_generator: bool = True,
    device: str = 'cuda',
    strict_serving: bool = False,
    source_release: Optional[str] = None,
    tokenizer_path: Optional[str] = None,
) -> Predictor:
    """
    Load trained model for inference.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config: Model configuration
        include_report_generator: Whether to load report generator
        device: Device to use
        
    Returns:
        Configured Predictor
    """
    # Load checkpoint first to get registry if available
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if strict_serving:
        _validate_strict_serving_checkpoint(checkpoint, config)
    checkpoint_digest = hashlib.sha256()
    with open(checkpoint_path, "rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            checkpoint_digest.update(chunk)
    checkpoint_version = checkpoint_digest.hexdigest()
    checkpoint_input_mode = checkpoint.get("model_input_mode", "legacy_npz")
    config.data.input_mode = _runtime_input_mode(checkpoint_input_mode)
    config.data.radiomics_normalization_path = resolve_radiomics_normalization_path(
        checkpoint.get("radiomics_contract"),
        config.data.radiomics_normalization_path,
    )
    validate_radiomics_model_contract(
        checkpoint.get("radiomics_contract"),
        checkpoint_input_mode,
        config.data.radiomics_normalization_path,
        config.data.radiomics_feature_buckets,
        config.data.radiomics_anatomy_buckets,
        config.model.radiomics_ablation_mode,
    )
    
    # Restore DataRegistry if saved in checkpoint
    registry = None
    if 'registry_state' in checkpoint:
        registry = DataRegistry.from_dict(checkpoint['registry_state'])
        num_findings = registry.num_findings
        num_diagnoses = registry.num_diagnoses
        logger.info(f"Loaded DataRegistry from checkpoint: {num_findings} findings, {num_diagnoses} diagnoses")
    else:
        # Fall back to config values or legacy defaults
        num_findings = config.data.num_findings or 30
        num_diagnoses = config.data.num_diagnoses or 15
        logger.info(f"No registry in checkpoint, using config: {num_findings} findings, {num_diagnoses} diagnoses")
    
    # Create models
    feature_extractor = FeatureExtractor(
        backbone=config.model.backbone,
        initialization_mode="random_init_for_ablation",
        cnn_output_dim=config.model.cnn_feature_dim * 2,
        radiomics_input_dim=config.data.radiomics_features_dim,
        radiomics_hidden_dim=config.model.radiomics_hidden_dim,
        radiomics_output_dim=config.model.radiomics_output_dim,
        fused_dim=config.model.fused_feature_dim,
        dropout=0.0,  # No dropout for inference
        patch_processing_group_size=config.model.patch_processing_group_size,
        radiomics_feature_buckets=config.data.radiomics_feature_buckets,
        radiomics_anatomy_buckets=config.data.radiomics_anatomy_buckets,
        radiomics_ablation_mode=config.model.radiomics_ablation_mode,
    )
    feature_state = checkpoint.get('feature_extractor_state_dict', {})
    checkpoint_has_multiseries = (
        checkpoint.get('model_input_mode') == 'multi_series'
        or any(key.startswith('series_attention') for key in feature_state.keys())
    )

    finding_classifier = FindingClassifier(
        input_dim=config.model.fused_feature_dim,
        hidden_dims=config.model.finding_hidden_dims,
        num_findings=num_findings,
        dropout=0.0,
    )
    
    diagnosis_reasoner = DiagnosisReasoner(
        num_findings=num_findings,
        hidden_dims=config.model.diagnosis_hidden_dims,
        num_diagnoses=num_diagnoses,
        dropout=0.0,
    )
    
    report_generator = None
    if include_report_generator:
        validate_opinion_contract(checkpoint.get("opinion_contract"))
        tokenizer_contract = checkpoint["opinion_contract"]["tokenizer"]
        report_generator = ReportGenerator(
            vocab_size=tokenizer_contract["vocab_size"],
            d_model=config.model.decoder_dim,
            nhead=config.model.decoder_heads,
            num_encoder_layers=config.model.findings_encoder_layers,
            num_decoder_layers=config.model.decoder_layers,
            dim_feedforward=config.model.decoder_ff_dim,
            dropout=0.0,
            max_length=config.model.max_report_length,
            pad_token_id=tokenizer_contract["pad_token_id"],
            bos_token_id=tokenizer_contract["bos_token_id"],
            eos_token_id=tokenizer_contract["eos_token_id"],
            diversity_penalty=checkpoint["opinion_contract"]["diversity_penalty"],
        )
    
    # Load model weights
    # Use strict=False to handle architecture variations (e.g., LayerNorm position changes)
    try:
        feature_extractor.load_state_dict(checkpoint['feature_extractor_state_dict'])
        logger.info("Loaded feature_extractor with exact match")
    except RuntimeError as e:
        if strict_serving:
            raise ValueError(
                "Strict serving rejects feature-extractor architecture mismatch"
            ) from e
        logger.warning(f"Exact match failed: {e}")
        logger.info("Attempting partial load with strict=False...")
        
        # Try partial loading
        missing_keys, unexpected_keys = feature_extractor.load_state_dict(
            checkpoint['feature_extractor_state_dict'], strict=False
        )
        
        if missing_keys:
            logger.warning(f"Missing keys in feature_extractor: {missing_keys}")
        if unexpected_keys:
            logger.warning(f"Unexpected keys in feature_extractor: {unexpected_keys}")
        
        # Check if critical layers are missing
        critical_missing = [k for k in missing_keys if not any(x in k for x in ['mlp.3', 'mlp.4', 'input_norm', 'series_attention'])]
        if critical_missing:
            logger.error(f"Critical layers missing: {critical_missing}")
            raise RuntimeError(f"Failed to load critical layers: {critical_missing}")
        
        logger.info("✓ Partial load successful - architecture mismatch handled")

    feature_extractor.enable_multiseries = bool(checkpoint_has_multiseries)
    if checkpoint.get('pretrained_initialization') is not None:
        feature_extractor.set_pretrained_initialization_report(
            checkpoint['pretrained_initialization']
        )
    if not feature_extractor.enable_multiseries:
        logger.warning(
            "Checkpoint has no multi-series attention weights; inference will use legacy first-series features"
        )

    finding_classifier.load_state_dict(checkpoint['finding_classifier_state_dict'])
    diagnosis_reasoner.load_state_dict(checkpoint['diagnosis_reasoner_state_dict'])
    
    if report_generator:
        if 'opinion_candidate_generator_state_dict' not in checkpoint:
            raise ValueError("Checkpoint is missing findings-only opinion model weights")
        report_generator.load_state_dict(
            checkpoint['opinion_candidate_generator_state_dict']
        )
    
    logger.info(f"Loaded model from {checkpoint_path}")
    
    # Create preprocessor
    preprocessor = Preprocessor(
        target_spacing=tuple(config.data.target_spacing),
        target_shape=(
            config.data.num_slices,
            config.data.slice_height,
            config.data.slice_width,
        ),
        radiomics_dim=config.data.radiomics_features_dim,
        extract_radiomics=True,
        multi_series=True,
        max_series_count=int(getattr(config.data, 'max_series_count', checkpoint.get('max_series_count', 4))),
        patch_shape=tuple(config.data.patch_shape),
        patch_overlap=tuple(config.data.patch_overlap),
        input_mode=config.data.input_mode,
    )
    
    # Load tokenizer - prefer saved tokenizer info from checkpoint
    tokenizer = None
    if strict_serving:
        if not tokenizer_path or not Path(tokenizer_path).exists():
            raise ValueError("Strict serving requires a bundled tokenizer artifact")
        if not HF_AVAILABLE:
            raise ValueError(
                "Strict serving requires transformers to load the bundled tokenizer"
            )
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path,
            local_files_only=True,
        )
        logger.info("Loaded strict bundled tokenizer from %s", tokenizer_path)
    elif 'tokenizer_name' in checkpoint:
        tokenizer_name = checkpoint['tokenizer_name']
        logger.info(f"Loading tokenizer from checkpoint: {tokenizer_name}")
        try:
            if HF_AVAILABLE:
                tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
                logger.info(f"Loaded HuggingFace tokenizer: {tokenizer_name} (vocab_size={tokenizer.vocab_size})")
            else:
                logger.warning("transformers library not available, falling back to custom tokenizer")
        except Exception as e:
            logger.warning(f"Failed to load tokenizer {tokenizer_name}: {e}")
    
    # Fallback to Bio_ClinicalBERT (default for Tier 2)
    if tokenizer is None and HF_AVAILABLE:
        try:
            tokenizer = AutoTokenizer.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")
            logger.info("Loaded default Bio_ClinicalBERT tokenizer")
        except Exception as e:
            logger.warning(f"Failed to load Bio_ClinicalBERT: {e}")
    
    # Final fallback to custom tokenizer
    if tokenizer is None:
        logger.warning("Using custom ReportTokenizer - report generation may not work correctly")
        if _RUNTIME_NAMESPACE:
            from ..data.tokenizer import ReportTokenizer
        else:
            from data.tokenizer import ReportTokenizer
        vocab_file = getattr(config.data, 'vocab_file', None)
        tokenizer = ReportTokenizer(vocab_path=vocab_file) if vocab_file else ReportTokenizer()
    
    opinion_contract = checkpoint.get("opinion_contract", {})
    if include_report_generator:
        validate_opinion_tokenizer(tokenizer, opinion_contract)
    calibration = opinion_contract.get("calibration", {})
    return Predictor(
        feature_extractor=feature_extractor,
        finding_classifier=finding_classifier,
        diagnosis_reasoner=diagnosis_reasoner,
        report_generator=report_generator,
        preprocessor=preprocessor,
        tokenizer=tokenizer,
        registry=registry,
        device=device,
        radiomics_normalization_path=config.data.radiomics_normalization_path,
        radiomics_feature_buckets=config.data.radiomics_feature_buckets,
        radiomics_anatomy_buckets=config.data.radiomics_anatomy_buckets,
        opinion_candidate_count=opinion_contract.get(
            "candidate_count",
            config.tier2.opinion_candidate_count,
        ),
        opinion_min_candidates=opinion_contract.get(
            "min_returned_candidates",
            config.tier2.opinion_min_candidates,
        ),
        opinion_max_candidates=opinion_contract.get(
            "max_returned_candidates",
            config.tier2.opinion_max_candidates,
        ),
        finding_threshold=opinion_contract.get(
            "present_threshold",
            config.tier2.opinion_present_threshold,
        ),
        opinion_duplicate_similarity=opinion_contract.get(
            "duplicate_similarity",
            config.tier2.opinion_duplicate_similarity,
        ),
        opinion_uncertain_threshold=opinion_contract.get(
            "uncertain_threshold",
            config.tier2.opinion_uncertain_threshold,
        ),
        opinion_calibration_temperature=calibration.get(
            "temperature",
            config.tier2.opinion_calibration_temperature,
        ),
        opinion_calibration_bias=calibration.get(
            "bias",
            config.tier2.opinion_calibration_bias,
        ),
        opinion_calibration_source_split=calibration.get("source_split", "unfitted"),
        visualization_cache_dir=str(Path(config.cache_dir) / "finding_visualizations"),
        visualization_model_version=checkpoint_version,
        visualization_source_release=(
            source_release
            or checkpoint.get("source_release")
            or checkpoint_version
        ),
        visualization_seed_threshold=config.model.visualization_seed_threshold,
        visualization_continuation_threshold=config.model.visualization_continuation_threshold,
        visualization_min_region_voxels=config.model.visualization_min_region_voxels,
        visualization_cleanup_days=config.model.visualization_cleanup_days,
    )
