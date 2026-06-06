"""Versioned report-supervision contract and validation helpers."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple


REPORT_SCHEMA_NAME = "scanalyze.structured_report"
REPORT_SCHEMA_VERSION = "2.0.0"

ASSERTION_PRESENT = "present"
ASSERTION_EXPLICITLY_ABSENT = "explicitly_absent"
ASSERTION_UNCERTAIN = "uncertain"
ASSERTION_NOT_MENTIONED = "not_mentioned"

ASSERTION_STATES = (
    ASSERTION_PRESENT,
    ASSERTION_EXPLICITLY_ABSENT,
    ASSERTION_UNCERTAIN,
    ASSERTION_NOT_MENTIONED,
)

ASSERTION_TO_CODE = {
    ASSERTION_EXPLICITLY_ABSENT: 0,
    ASSERTION_UNCERTAIN: 1,
    ASSERTION_PRESENT: 2,
    ASSERTION_NOT_MENTIONED: 3,
}

ASSERTION_TO_TARGET_MASK = {
    ASSERTION_PRESENT: (1.0, 1.0),
    ASSERTION_EXPLICITLY_ABSENT: (0.0, 1.0),
    ASSERTION_UNCERTAIN: (0.5, 1.0),
    ASSERTION_NOT_MENTIONED: (0.0, 0.0),
}


def stable_concept_id(finding: str) -> str:
    normalized = finding.lower().strip().replace(" ", "_").replace("-", "_")
    return f"internal:{normalized}"


def finding_from_concept_id(concept_id: str) -> str:
    return concept_id.split(":", 1)[-1]


def approved_report_text(report: Mapping) -> Tuple[str, str]:
    approved = report.get("approved_report", {})
    findings = approved.get("findings") if isinstance(approved, Mapping) else None
    opinion = approved.get("opinion") if isinstance(approved, Mapping) else None

    if findings is None:
        findings = report.get("findings_text")
    if findings is None and isinstance(report.get("findings"), str):
        findings = report["findings"]

    if opinion is None:
        opinion = report.get("opinion_text")
    if opinion is None and isinstance(report.get("opinion"), str):
        opinion = report["opinion"]

    return str(findings or ""), str(opinion or "")


def build_structured_report(findings: str, opinion: str, **metadata) -> Dict:
    if not isinstance(findings, str) or not isinstance(opinion, str):
        raise ValueError("Approved findings and opinion must be strings")
    report = {
        "schema_name": REPORT_SCHEMA_NAME,
        "schema_version": REPORT_SCHEMA_VERSION,
        "approved_report": {
            "findings": findings,
            "opinion": opinion,
        },
        "findings": findings,
        "opinion": opinion,
        # Compatibility aliases. These must remain byte-for-byte equal to the
        # approved source text and are never used interchangeably with labels.
        "findings_text": findings,
        "opinion_text": opinion,
        "full_report": findings + "\n" + opinion,
        "diagnosis": "",
        "diagnosis_specific": "",
        "finding_assertions": [],
        "parser_audit": {},
    }
    report.update(metadata)
    return report


def validate_structured_report(report: Mapping) -> None:
    if report.get("schema_name") != REPORT_SCHEMA_NAME:
        raise ValueError(f"Unsupported report schema: {report.get('schema_name')}")
    if report.get("schema_version") != REPORT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported report schema version: {report.get('schema_version')}")

    findings_text, opinion_text = approved_report_text(report)
    approved = report.get("approved_report")
    if not isinstance(approved, Mapping):
        raise ValueError("Report is missing approved_report")
    if approved.get("findings") != findings_text or approved.get("opinion") != opinion_text:
        raise ValueError("Approved report text does not round-trip exactly")
    if report.get("findings") != findings_text or report.get("opinion") != opinion_text:
        raise ValueError("Top-level approved report text does not round-trip exactly")

    assertions = report.get("finding_assertions")
    if not isinstance(assertions, list):
        raise ValueError("finding_assertions must be a list")
    if assertions:
        expected_hash = hashlib.sha256(findings_text.encode("utf-8")).hexdigest()
        actual_hash = report.get("parser_audit", {}).get("findings_text_sha256")
        if actual_hash != expected_hash:
            raise ValueError("Finding assertions are stale or missing their source text hash")

    seen = set()
    for assertion in assertions:
        concept_id = assertion.get("concept_id")
        state = assertion.get("assertion")
        if not concept_id or concept_id in seen:
            raise ValueError(f"Invalid or duplicate assertion concept_id: {concept_id}")
        if state not in ASSERTION_STATES:
            raise ValueError(f"Invalid assertion state for {concept_id}: {state}")
        source_spans = assertion.get("source_spans", [])
        if state == ASSERTION_NOT_MENTIONED and source_spans:
            raise ValueError(f"Not-mentioned assertion cannot have source spans: {concept_id}")
        if state != ASSERTION_NOT_MENTIONED and not source_spans:
            raise ValueError(f"Mentioned assertion must have source spans: {concept_id}")
        seen.add(concept_id)


def assertion_targets(
    assertions: Iterable[Mapping],
    finding_to_index: Mapping[str, int],
) -> Tuple[List[float], List[float], List[int]]:
    size = len(finding_to_index)
    targets = [0.0] * size
    loss_mask = [0.0] * size
    assertion_codes = [ASSERTION_TO_CODE[ASSERTION_NOT_MENTIONED]] * size

    for item in assertions:
        finding = item.get("finding") or finding_from_concept_id(item.get("concept_id", ""))
        normalized = finding.lower().strip().replace(" ", "_").replace("-", "_")
        index = finding_to_index.get(normalized)
        state = item.get("assertion")
        if state not in ASSERTION_TO_TARGET_MASK:
            continue
        if index is None:
            if state != ASSERTION_NOT_MENTIONED:
                raise ValueError(f"Mentioned concept is missing from finding catalog: {normalized}")
            continue
        targets[index], loss_mask[index] = ASSERTION_TO_TARGET_MASK[state]
        assertion_codes[index] = ASSERTION_TO_CODE[state]

    return targets, loss_mask, assertion_codes


def summarize_parser_audits(reports: Iterable[Mapping]) -> Dict:
    assertion_counts = Counter()
    warning_counts = Counter()
    unparsed_sentences = 0
    reports_seen = 0

    for report in reports:
        reports_seen += 1
        audit = report.get("parser_audit", {})
        assertion_counts.update(audit.get("assertion_counts", {}))
        warning_counts.update(audit.get("warning_counts", {}))
        unparsed_sentences += len(audit.get("unparsed_sentences", []))

    return {
        "schema_name": "scanalyze.report_parser_audit",
        "schema_version": REPORT_SCHEMA_VERSION,
        "reports_seen": reports_seen,
        "assertion_counts": dict(sorted(assertion_counts.items())),
        "warning_counts": dict(sorted(warning_counts.items())),
        "unparsed_sentence_count": unparsed_sentences,
        "not_mentioned_as_absent_count": 0,
    }


def write_parser_audit_summary(report_paths: Iterable[Path], output_path: Path) -> Dict:
    reports = []
    for report_path in report_paths:
        with open(report_path, "r", encoding="utf-8") as handle:
            reports.append(json.load(handle))
    summary = summarize_parser_audits(reports)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return deepcopy(summary)
