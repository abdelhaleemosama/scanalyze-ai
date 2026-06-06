import hashlib

import pytest

from data.report_nlp_parser import ReportNLPParser
from data.report_schema import (
    ASSERTION_EXPLICITLY_ABSENT,
    ASSERTION_NOT_MENTIONED,
    ASSERTION_PRESENT,
    ASSERTION_TO_CODE,
    ASSERTION_UNCERTAIN,
    approved_report_text,
    assertion_targets,
    build_structured_report,
    validate_structured_report,
)


def _parser(findings):
    parser = ReportNLPParser.__new__(ReportNLPParser)
    parser._findings_list = findings
    parser._use_embeddings = False
    parser._registry = None
    parser._diagnosis_descriptions = {"normal": "normal chest CT"}
    return parser


def _assertions_by_finding(parsed):
    return {item["finding"]: item for item in parsed["finding_assertions"]}


def test_four_state_assertions_come_from_findings_only():
    parser = _parser(["atelectasis", "pleural_effusion", "nodule", "fibrosis"])
    parsed = parser.parse_report(
        findings_text=(
            "Mild right atelectasis. No pleural effusion. "
            "A possible pulmonary nodule is present."
        ),
        opinion_text="Findings are consistent with fibrosis.",
    )
    assertions = _assertions_by_finding(parsed)

    assert assertions["atelectasis"]["assertion"] == ASSERTION_PRESENT
    assert assertions["pleural_effusion"]["assertion"] == ASSERTION_EXPLICITLY_ABSENT
    assert assertions["nodule"]["assertion"] == ASSERTION_UNCERTAIN
    assert assertions["fibrosis"]["assertion"] == ASSERTION_NOT_MENTIONED
    assert parsed["parser_audit"]["not_mentioned_as_absent_count"] == 0


def test_opinion_changes_cannot_change_finding_assertions():
    parser = _parser(["atelectasis", "pleural_effusion"])
    first = parser.parse_report("Atelectasis.", "Pleural effusion.")
    second = parser.parse_report("Atelectasis.", "No pleural effusion.")

    assert first["finding_assertions"] == second["finding_assertions"]


def test_conflicting_local_assertions_retain_source_spans_and_become_uncertain():
    parser = _parser(["atelectasis"])
    parsed = parser.parse_report(
        "Mild atelectasis. No atelectasis is identified.",
        "",
    )
    assertion = parsed["finding_assertions"][0]

    assert assertion["assertion"] == ASSERTION_UNCERTAIN
    assert len(assertion["source_spans"]) == 2
    assert assertion["parsing_warnings"] == ["conflicting_local_assertions"]


def test_mixed_assertions_in_one_clause_use_nearest_local_cue():
    parser = _parser(["nodule", "pleural_effusion"])
    parsed = parser.parse_report("Possible nodule and no pleural effusion.", "")
    assertions = _assertions_by_finding(parsed)

    assert assertions["nodule"]["assertion"] == ASSERTION_UNCERTAIN
    assert assertions["pleural_effusion"]["assertion"] == ASSERTION_EXPLICITLY_ABSENT


def test_no_change_phrase_is_not_treated_as_explicit_absence():
    parser = _parser(["atelectasis"])
    parsed = parser.parse_report("No interval change in mild atelectasis.", "")

    assert parsed["finding_assertions"][0]["assertion"] == ASSERTION_PRESENT


def test_not_mentioned_has_zero_assertion_loss_mask():
    assertions = [
        {"concept_id": "internal:atelectasis", "assertion": ASSERTION_PRESENT},
        {"concept_id": "internal:effusion", "assertion": ASSERTION_EXPLICITLY_ABSENT},
        {"concept_id": "internal:nodule", "assertion": ASSERTION_UNCERTAIN},
        {"concept_id": "internal:fibrosis", "assertion": ASSERTION_NOT_MENTIONED},
    ]
    targets, loss_mask, codes = assertion_targets(
        assertions,
        {"atelectasis": 0, "effusion": 1, "nodule": 2, "fibrosis": 3},
    )

    assert targets == [1.0, 0.0, 0.5, 0.0]
    assert loss_mask == [1.0, 1.0, 1.0, 0.0]
    assert codes[3] == ASSERTION_TO_CODE[ASSERTION_NOT_MENTIONED]


def test_approved_text_round_trips_exactly():
    findings = "  Mild atelectasis.\r\nNo effusion.  "
    opinion = "Atelectatic change.\n"
    report = build_structured_report(findings, opinion)
    report["finding_assertions"] = [
        {
            "concept_id": "internal:atelectasis",
            "finding": "atelectasis",
            "assertion": ASSERTION_PRESENT,
            "source_spans": [{"start": 2, "end": 19, "text": "Mild atelectasis."}],
        }
    ]
    report["parser_audit"]["findings_text_sha256"] = hashlib.sha256(
        findings.encode("utf-8")
    ).hexdigest()

    validate_structured_report(report)
    assert approved_report_text(report) == (findings, opinion)


def test_parser_enrichment_produces_valid_structured_report():
    parser = _parser(["atelectasis", "pleural_effusion"])
    report = parser.enrich_report_json(
        build_structured_report("Atelectasis. No pleural effusion.", "Atelectatic change.")
    )

    validate_structured_report(report)
    assert report["findings"] == "Atelectasis. No pleural effusion."
    assert report["parser_audit"]["not_mentioned_as_absent_count"] == 0


def test_invalid_assertion_state_is_rejected():
    report = build_structured_report("Atelectasis.", "")
    report["finding_assertions"] = [
        {"concept_id": "internal:atelectasis", "assertion": "negative"}
    ]
    report["parser_audit"]["findings_text_sha256"] = hashlib.sha256(
        "Atelectasis.".encode("utf-8")
    ).hexdigest()

    with pytest.raises(ValueError, match="Invalid assertion state"):
        validate_structured_report(report)
