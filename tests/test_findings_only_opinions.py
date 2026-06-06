"""Contract tests for Upgrade 5 findings-only ranked opinions."""

import inspect

import pytest

from models.opinion_pipeline import (
    INSUFFICIENT_EVIDENCE_TEXT,
    FindingsOnlyOpinionPipeline,
    IndependentConfidenceCalibrator,
    build_opinion_contract,
    deterministic_scheduled_sampling_choice,
    validate_opinion_contract,
)
from models.report_generator import ReportGenerator


FORBIDDEN_INPUT_NAMES = {
    "features",
    "image",
    "patch",
    "series",
    "study",
    "radiomics",
    "diagnosis",
    "diagnosis_class",
}


def _findings():
    return {
        "text": "Atelectasis. No pleural effusion. Possible nodule.",
        "items": [
            {
                "finding_id": "finding-1",
                "concept_id": "internal:atelectasis",
                "finding": "atelectasis",
                "text": "Atelectasis.",
                "confidence": 0.9,
                "assertion": "present",
                "locations": [],
            },
            {
                "finding_id": "finding-2",
                "concept_id": "internal:pleural_effusion",
                "finding": "pleural effusion",
                "text": "No pleural effusion.",
                "confidence": 0.95,
                "assertion": "explicitly_absent",
                "locations": [],
            },
            {
                "finding_id": "finding-3",
                "concept_id": "internal:nodule",
                "finding": "nodule",
                "text": "Possible nodule.",
                "confidence": 0.6,
                "assertion": "uncertain",
                "locations": [],
            },
        ],
    }


def test_opinion_model_api_has_findings_only_inputs():
    for method in (
        ReportGenerator.__init__,
        ReportGenerator.forward,
        ReportGenerator.generate,
        ReportGenerator.generate_candidates,
    ):
        assert not FORBIDDEN_INPUT_NAMES.intersection(inspect.signature(method).parameters)
    assert not FORBIDDEN_INPUT_NAMES.intersection(
        inspect.signature(FindingsOnlyOpinionPipeline.build_output).parameters
    )


def test_supported_candidates_are_ranked_with_valid_citations_and_confidence():
    pipeline = FindingsOnlyOpinionPipeline(
        known_findings=["atelectasis", "pleural effusion", "nodule", "fibrosis"]
    )
    candidates = [
        {"text": "Atelectasis.", "raw_score": 2.0},
        {"text": "Possible nodule.", "raw_score": 1.0},
        {"text": "Atelectasis.", "raw_score": 0.5},
        {"text": "No atelectasis.", "raw_score": 4.0},
        {"text": "Pleural effusion.", "raw_score": 3.0},
        {"text": "Nodule.", "raw_score": 3.0},
        {"text": "Possible fibrosis.", "raw_score": 3.0},
    ]

    output = pipeline.build_output(_findings(), candidates)

    assert 2 <= len(output["opinion"]) <= 4
    assert [item["rank"] for item in output["opinion"]] == [1, 2]
    assert {item["text"] for item in output["opinion"]} == {
        "Atelectasis.",
        "Possible nodule.",
    }
    valid_ids = {item["finding_id"] for item in output["findings"]["items"]}
    for item in output["opinion"]:
        assert item["supporting_finding_ids"]
        assert set(item["supporting_finding_ids"]).issubset(valid_ids)
        assert 0.0 <= item["confidence"] <= 1.0


def test_insufficient_supported_candidates_returns_explicit_failure():
    output = FindingsOnlyOpinionPipeline(
        known_findings=["atelectasis"],
    ).build_output(
        {"text": "", "items": []},
        [{"text": "Atelectasis.", "raw_score": 5.0}],
    )

    assert output["opinion"] == [
        {
            "rank": 1,
            "text": INSUFFICIENT_EVIDENCE_TEXT,
            "confidence": 0.0,
            "supporting_finding_ids": [],
            "status": "insufficient_evidence",
        }
    ]


def test_calibration_is_independent_and_rejects_training_fit():
    calibrator = IndependentConfidenceCalibrator()
    first = calibrator.calibrate(1.0)
    second = calibrator.calibrate(1.0)

    assert first == second
    assert first + second > 1.0
    with pytest.raises(ValueError, match="validation/calibration"):
        calibrator.fit([0.0, 1.0], [0, 1], split="train")


def test_contract_and_scheduled_sampling_are_deterministic():
    contract = build_opinion_contract(
        8,
        2,
        4,
        vocab_size=100,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    validate_opinion_contract(contract)
    with pytest.raises(ValueError, match="missing"):
        validate_opinion_contract(None)

    first = deterministic_scheduled_sampling_choice(7, "case-123", 0.4)
    second = deterministic_scheduled_sampling_choice(7, "case-123", 0.4)
    assert first == second
