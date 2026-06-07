"""Verification, calibration, and ranking for findings-only opinions."""

import hashlib
import math
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

if __package__ and __package__.startswith("scanalyze_ai_runtime."):
    from ..data.report_schema import (
        ASSERTION_EXPLICITLY_ABSENT,
        ASSERTION_PRESENT,
        ASSERTION_UNCERTAIN,
        stable_concept_id,
    )
else:
    from data.report_schema import (
        ASSERTION_EXPLICITLY_ABSENT,
        ASSERTION_PRESENT,
        ASSERTION_UNCERTAIN,
        stable_concept_id,
    )


OPINION_CONTRACT_NAME = "scanalyze.findings_only_ranked_opinions"
OPINION_CONTRACT_VERSION = "1.0.0"
INSUFFICIENT_EVIDENCE_TEXT = "Insufficient findings evidence for a supported opinion."
REQUIRED_FORBIDDEN_INPUTS = {
    "image",
    "patch",
    "series",
    "study",
    "radiomics",
    "diagnosis_class",
}

NEGATION_PATTERN = re.compile(
    r"\b(no(?!\s+(?:interval\s+)?change\b)|"
    r"not(?!\s+(?:excluded?|ruled\s+out)\b)|"
    r"without|absent|negative for|resolved|resolution of)\b",
    re.IGNORECASE,
)
UNCERTAINTY_PATTERN = re.compile(
    r"\b(possible|possibly|probable|probably|may|might|could|suggests?|"
    r"suspicious|indeterminate|cannot exclude|likely)\b",
    re.IGNORECASE,
)
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
LOCATION_TERMS = {
    "left",
    "right",
    "bilateral",
    "upper",
    "lower",
    "middle",
    "apical",
    "basal",
    "central",
    "peripheral",
    "anterior",
    "posterior",
}


def normalize_text(text: str) -> str:
    return " ".join(TOKEN_PATTERN.findall(str(text).lower()))


def deterministic_scheduled_sampling_choice(
    epoch: int,
    case_id: str,
    probability: float,
) -> bool:
    """Make a repeatable scheduled-sampling decision for one case and epoch."""
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True
    digest = hashlib.sha256(f"{epoch}:{case_id}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return value < probability


def build_opinion_contract(
    candidate_count: int,
    min_candidates: int,
    max_candidates: int,
    calibration: Optional[Mapping] = None,
    duplicate_similarity: float = 0.8,
    diversity_penalty: float = 0.3,
    present_threshold: float = 0.5,
    uncertain_threshold: float = 0.35,
    vocab_size: Optional[int] = None,
    pad_token_id: Optional[int] = None,
    bos_token_id: Optional[int] = None,
    eos_token_id: Optional[int] = None,
) -> Dict:
    if candidate_count <= 4:
        raise ValueError("Opinion contract requires generation of more than four candidates")
    if min_candidates < 2 or max_candidates > 4 or min_candidates > max_candidates:
        raise ValueError("Opinion contract must return between two and four candidates")
    if not 0.0 <= uncertain_threshold <= present_threshold <= 1.0:
        raise ValueError("Opinion contract finding thresholds are invalid")
    if not 0.0 <= duplicate_similarity <= 1.0:
        raise ValueError("Opinion contract duplicate similarity is invalid")
    if diversity_penalty < 0.0:
        raise ValueError("Opinion contract diversity penalty is invalid")
    return {
        "schema_name": OPINION_CONTRACT_NAME,
        "schema_version": OPINION_CONTRACT_VERSION,
        "condition_inputs": ["findings_text"],
        "forbidden_inputs": sorted(REQUIRED_FORBIDDEN_INPUTS),
        "candidate_count": int(candidate_count),
        "min_returned_candidates": int(min_candidates),
        "max_returned_candidates": int(max_candidates),
        "duplicate_similarity": float(duplicate_similarity),
        "diversity_penalty": float(diversity_penalty),
        "present_threshold": float(present_threshold),
        "uncertain_threshold": float(uncertain_threshold),
        "tokenizer": {
            "vocab_size": vocab_size,
            "pad_token_id": pad_token_id,
            "bos_token_id": bos_token_id,
            "eos_token_id": eos_token_id,
        },
        "confidence_normalization": "independent_sigmoid",
        "calibration": dict(calibration or {}),
    }


def validate_opinion_contract(contract: Optional[Mapping]) -> None:
    if not contract:
        raise ValueError("Checkpoint is missing the findings-only opinion contract")
    if contract.get("schema_name") != OPINION_CONTRACT_NAME:
        raise ValueError(f"Unsupported opinion contract: {contract.get('schema_name')}")
    if contract.get("schema_version") != OPINION_CONTRACT_VERSION:
        raise ValueError(
            f"Unsupported opinion contract version: {contract.get('schema_version')}"
        )
    if contract.get("condition_inputs") != ["findings_text"]:
        raise ValueError("Opinion model must be conditioned only on findings_text")
    if not REQUIRED_FORBIDDEN_INPUTS.issubset(set(contract.get("forbidden_inputs", []))):
        raise ValueError("Opinion contract is missing required forbidden inputs")
    if contract.get("confidence_normalization") != "independent_sigmoid":
        raise ValueError("Opinion confidence must be calibrated independently")
    if int(contract.get("candidate_count", 0)) <= 4:
        raise ValueError("Opinion contract must generate more than four candidates")
    minimum = int(contract.get("min_returned_candidates", 0))
    maximum = int(contract.get("max_returned_candidates", 0))
    if minimum < 2 or maximum > 4 or minimum > maximum:
        raise ValueError("Opinion contract must return between two and four candidates")
    if not 0.0 <= float(contract.get("duplicate_similarity", -1.0)) <= 1.0:
        raise ValueError("Opinion contract duplicate similarity is invalid")
    if float(contract.get("diversity_penalty", -1.0)) < 0.0:
        raise ValueError("Opinion contract diversity penalty is invalid")
    calibration_split = contract.get("calibration", {}).get("source_split", "unfitted")
    if calibration_split not in {"unfitted", "validation", "calibration"}:
        raise ValueError("Opinion confidence calibration used a forbidden data split")
    tokenizer = contract.get("tokenizer", {})
    if not tokenizer.get("vocab_size"):
        raise ValueError("Opinion contract is missing tokenizer vocabulary metadata")
    for key in ("pad_token_id", "bos_token_id", "eos_token_id"):
        if tokenizer.get(key) is None:
            raise ValueError(f"Opinion contract is missing tokenizer {key}")


def validate_opinion_tokenizer(tokenizer, contract: Mapping) -> None:
    """Reject tokenizers that do not exactly match the opinion checkpoint."""
    validate_opinion_contract(contract)
    expected = contract["tokenizer"]
    actual = {
        "vocab_size": int(tokenizer.vocab_size),
        "pad_token_id": tokenizer.pad_token_id,
        "bos_token_id": (
            tokenizer.bos_token_id
            if getattr(tokenizer, "bos_token_id", None) is not None
            else getattr(tokenizer, "cls_token_id", None)
        ),
        "eos_token_id": (
            tokenizer.eos_token_id
            if getattr(tokenizer, "eos_token_id", None) is not None
            else getattr(tokenizer, "sep_token_id", None)
        ),
    }
    mismatches = {
        key: {"expected": expected[key], "actual": actual[key]}
        for key in expected
        if expected[key] != actual[key]
    }
    if mismatches:
        raise ValueError(f"Opinion tokenizer does not match checkpoint contract: {mismatches}")


class FindingsGenerator:
    """Build the structured findings boundary consumed by opinion generation."""

    def __init__(self, present_threshold: float = 0.5, uncertain_threshold: float = 0.35):
        if not 0.0 <= uncertain_threshold <= present_threshold <= 1.0:
            raise ValueError("Finding thresholds must satisfy 0 <= uncertain <= present <= 1")
        self.present_threshold = present_threshold
        self.uncertain_threshold = uncertain_threshold

    def from_probabilities(
        self,
        finding_names: Sequence[str],
        probabilities: Sequence[float],
    ) -> Dict:
        items = []
        for name, probability in zip(finding_names, probabilities):
            display_name = str(name).replace("_", " ")
            confidence = float(probability)
            if confidence < self.uncertain_threshold:
                continue
            assertion = (
                ASSERTION_PRESENT
                if confidence >= self.present_threshold
                else ASSERTION_UNCERTAIN
            )
            items.append(
                {
                    "finding_id": f"finding-{len(items) + 1}",
                    "concept_id": stable_concept_id(display_name),
                    "text": (
                        f"Possible {display_name}."
                        if assertion == ASSERTION_UNCERTAIN
                        else f"{display_name}."
                    ),
                    "confidence": confidence,
                    "assertion": assertion,
                    "finding": display_name,
                    "locations": [],
                }
            )
        return {
            "text": " ".join(item["text"] for item in items),
            "items": items,
        }

    def from_assertions(
        self,
        findings_text: str,
        assertions: Iterable[Mapping],
    ) -> Dict:
        items = []
        for assertion in assertions:
            state = assertion.get("assertion")
            if state not in {
                ASSERTION_PRESENT,
                ASSERTION_UNCERTAIN,
                ASSERTION_EXPLICITLY_ABSENT,
            }:
                continue
            finding = assertion.get("finding") or str(
                assertion.get("concept_id", "")
            ).split(":", 1)[-1].replace("_", " ")
            items.append(
                {
                    "finding_id": f"finding-{len(items) + 1}",
                    "concept_id": assertion.get("concept_id")
                    or stable_concept_id(finding),
                    "text": finding,
                    "confidence": float(assertion.get("parser_confidence", 1.0)),
                    "assertion": state,
                    "finding": finding,
                    "locations": list(assertion.get("locations", [])),
                }
            )
        return {"text": str(findings_text), "items": items}


class OpinionSupportVerifier:
    """Reject candidates that are not supported by the supplied findings."""

    def __init__(self, known_findings: Optional[Sequence[str]] = None):
        self.known_findings = sorted(
            {normalize_text(name) for name in (known_findings or []) if normalize_text(name)},
            key=len,
            reverse=True,
        )

    @staticmethod
    def _finding_aliases(item: Mapping) -> Set[str]:
        values = {
            item.get("finding", ""),
            item.get("text", ""),
            str(item.get("concept_id", "")).split(":", 1)[-1].replace("_", " "),
        }
        return {normalize_text(value) for value in values if normalize_text(value)}

    def verify(self, candidate: Mapping, findings: Mapping) -> Dict:
        text = str(candidate.get("text", "")).strip()
        normalized = normalize_text(text)
        reasons = []
        support = []
        candidate_negated = bool(NEGATION_PATTERN.search(text))
        candidate_uncertain = bool(UNCERTAINTY_PATTERN.search(text))
        candidate_locations = LOCATION_TERMS.intersection(normalized.split())

        supplied_aliases = set()
        for item in findings.get("items", []):
            aliases = self._finding_aliases(item)
            supplied_aliases.update(aliases)
            if not any(alias and alias in normalized for alias in aliases):
                continue

            assertion = item.get("assertion")
            if assertion == ASSERTION_EXPLICITLY_ABSENT and not candidate_negated:
                reasons.append("contradicts_explicit_absence")
                continue
            if assertion in {ASSERTION_PRESENT, ASSERTION_UNCERTAIN} and candidate_negated:
                reasons.append("negation_mismatch")
                continue
            if assertion == ASSERTION_UNCERTAIN and not candidate_uncertain:
                reasons.append("uncertainty_mismatch")
                continue

            finding_locations = {
                normalize_text(location)
                for location in item.get("locations", [])
                if normalize_text(location)
            }
            if candidate_locations:
                if not finding_locations:
                    reasons.append("unsupported_location")
                    continue
                if not any(location in normalized for location in finding_locations):
                    reasons.append("location_mismatch")
                    continue
            support.append(str(item["finding_id"]))

        unsupported_known = [
            name
            for name in self.known_findings
            if name in normalized
            and not any(name in alias or alias in name for alias in supplied_aliases)
        ]
        if unsupported_known:
            reasons.append("unsupported_known_concept")
        if not support:
            reasons.append("no_supporting_findings")

        return {
            "text": text,
            "raw_score": float(candidate.get("raw_score", 0.0)),
            "supporting_finding_ids": sorted(set(support)),
            "accepted": not reasons,
            "rejection_reasons": sorted(set(reasons)),
        }


class IndependentConfidenceCalibrator:
    """Calibrate every candidate independently, never with a candidate softmax."""

    def __init__(
        self,
        temperature: float = 1.0,
        bias: float = 0.0,
        source_split: str = "unfitted",
    ):
        if temperature <= 0:
            raise ValueError("Calibration temperature must be positive")
        if source_split not in {"unfitted", "validation", "calibration"}:
            raise ValueError("Confidence calibration used a forbidden data split")
        self.temperature = float(temperature)
        self.bias = float(bias)
        self.source_split = source_split

    def calibrate(self, raw_score: float) -> float:
        value = float(raw_score) / self.temperature + self.bias
        if value >= 0:
            return float(1.0 / (1.0 + math.exp(-value)))
        exp_value = math.exp(value)
        return float(exp_value / (1.0 + exp_value))

    def fit(
        self,
        raw_scores: Sequence[float],
        labels: Sequence[int],
        split: str,
    ) -> "IndependentConfidenceCalibrator":
        if split not in {"validation", "calibration"}:
            raise ValueError("Confidence calibration may use only validation/calibration data")
        if len(raw_scores) != len(labels) or not raw_scores:
            raise ValueError("Calibration requires aligned non-empty scores and labels")

        best = None
        for temperature in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
            for bias in (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0):
                loss = 0.0
                for score, label in zip(raw_scores, labels):
                    probability = IndependentConfidenceCalibrator(
                        temperature, bias
                    ).calibrate(score)
                    probability = min(max(probability, 1e-8), 1.0 - 1e-8)
                    loss -= label * math.log(probability) + (1 - label) * math.log(
                        1.0 - probability
                    )
                candidate = (loss, temperature, bias)
                if best is None or candidate < best:
                    best = candidate
        _, self.temperature, self.bias = best
        self.source_split = split
        return self

    def to_dict(self) -> Dict:
        return {
            "temperature": self.temperature,
            "bias": self.bias,
            "source_split": self.source_split,
        }


class OpinionDeduplicatorRanker:
    """Remove duplicates and return 2-4 independently scored opinions."""

    def __init__(
        self,
        calibrator: Optional[IndependentConfidenceCalibrator] = None,
        min_candidates: int = 2,
        max_candidates: int = 4,
        duplicate_similarity: float = 0.8,
    ):
        if min_candidates < 2 or max_candidates > 4 or min_candidates > max_candidates:
            raise ValueError("Ranked opinion output must retain between 2 and 4 candidates")
        if not 0.0 <= duplicate_similarity <= 1.0:
            raise ValueError("Duplicate similarity must be within [0, 1]")
        self.calibrator = calibrator or IndependentConfidenceCalibrator()
        self.min_candidates = min_candidates
        self.max_candidates = max_candidates
        self.duplicate_similarity = duplicate_similarity

    @staticmethod
    def _token_set(text: str) -> Set[str]:
        return set(normalize_text(text).split())

    def _is_duplicate(self, candidate: Mapping, retained: Sequence[Mapping]) -> bool:
        candidate_tokens = self._token_set(candidate["text"])
        for item in retained:
            item_tokens = self._token_set(item["text"])
            union = candidate_tokens | item_tokens
            similarity = len(candidate_tokens & item_tokens) / max(1, len(union))
            if similarity >= self.duplicate_similarity:
                return True
        return False

    def rank(self, verified_candidates: Iterable[Mapping]) -> List[Dict]:
        accepted = [dict(item) for item in verified_candidates if item.get("accepted")]
        for item in accepted:
            item["confidence"] = self.calibrator.calibrate(item["raw_score"])
        accepted.sort(
            key=lambda item: (
                -item["confidence"],
                normalize_text(item["text"]),
            )
        )

        retained = []
        for item in accepted:
            if self._is_duplicate(item, retained):
                continue
            retained.append(item)
            if len(retained) == self.max_candidates:
                break

        if len(retained) < self.min_candidates:
            return [
                {
                    "rank": 1,
                    "text": INSUFFICIENT_EVIDENCE_TEXT,
                    "confidence": 0.0,
                    "supporting_finding_ids": [],
                    "status": "insufficient_evidence",
                }
            ]

        return [
            {
                "rank": rank,
                "text": item["text"],
                "confidence": float(item["confidence"]),
                "supporting_finding_ids": list(item["supporting_finding_ids"]),
            }
            for rank, item in enumerate(retained, start=1)
        ]


class FindingsOnlyOpinionPipeline:
    """End-to-end verifier/ranker that accepts findings and candidates only."""

    def __init__(
        self,
        known_findings: Optional[Sequence[str]] = None,
        calibrator: Optional[IndependentConfidenceCalibrator] = None,
        min_candidates: int = 2,
        max_candidates: int = 4,
        duplicate_similarity: float = 0.8,
    ):
        self.verifier = OpinionSupportVerifier(known_findings)
        self.ranker = OpinionDeduplicatorRanker(
            calibrator=calibrator,
            min_candidates=min_candidates,
            max_candidates=max_candidates,
            duplicate_similarity=duplicate_similarity,
        )

    def build_output(
        self,
        findings: Mapping,
        candidates: Iterable[Mapping],
    ) -> Dict:
        findings_output = {
            "text": str(findings.get("text", "")),
            "items": [dict(item) for item in findings.get("items", [])],
        }
        finding_ids = [item.get("finding_id") for item in findings_output["items"]]
        if any(not finding_id for finding_id in finding_ids):
            raise ValueError("Every finding item must have a finding_id")
        if len(finding_ids) != len(set(finding_ids)):
            raise ValueError("Finding IDs must be unique before opinion verification")
        verified = [
            self.verifier.verify(candidate, findings_output)
            for candidate in candidates
        ]
        return {
            "schema_name": OPINION_CONTRACT_NAME,
            "schema_version": OPINION_CONTRACT_VERSION,
            "findings": findings_output,
            "opinion": self.ranker.rank(verified),
        }
