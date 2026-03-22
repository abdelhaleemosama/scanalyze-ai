"""
Report format checker and converter for Tier 2 data.

Converts raw .txt report files (containing JSON with 'findings' and 'opinion' fields)
into the expected .json format used by Tier2Dataset and the NLP parser.

Output schema includes both ML-training fields and structured-report fields:
  - diagnosis:          normalized ML label (filled by NLP parser later)
  - diagnosis_specific: full-specificity phrase (filled by NLP parser later)
  - findings:           flat {finding: bool} dict (filled by NLP parser later)
  - findings_detailed:  [{finding, location, severity, present}] (filled by NLP parser later)
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def check_and_convert_reports(reports_dir: str, output_dir: str = None) -> int:
    """
    Scan a directory for .txt report files, convert them to the expected .json format.

    Already-correct .json files are skipped. For each .txt file, reads the raw JSON,
    converts fields, and saves as .json in output_dir (or replaces .txt in-place).

    Args:
        reports_dir: Directory containing .txt (or .json) report files.
        output_dir:  Directory to write converted .json files. If None, writes
                     alongside the source file (replacing .txt extension with .json).

    Returns:
        Number of files converted.
    """
    reports_path = Path(reports_dir)
    out_path = Path(output_dir) if output_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    converted = 0

    for txt_file in sorted(reports_path.glob("*.txt")):
        try:
            with open(txt_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception as e:
            logger.warning(f"Skipping {txt_file.name}: could not parse JSON — {e}")
            continue

        findings_text = raw.get("findings", "")
        opinion_text = raw.get("opinion", "")

        converted_report = {
            "patient_id":         raw.get("patient_id", ""),
            "patient_name":       raw.get("patient_name", ""),
            "findings_text":      findings_text,
            "opinion_text":       opinion_text,
            "full_report":        findings_text + "\n" + opinion_text,
            # ML training fields — filled by NLP parser
            "diagnosis":          "",
            "diagnosis_specific": "",
            "findings":           {},
            "findings_detailed":  [],
        }

        dest_dir = out_path if out_path else txt_file.parent
        dest_file = dest_dir / (txt_file.stem + ".json")

        with open(dest_file, "w", encoding="utf-8") as f:
            json.dump(converted_report, f, indent=2)

        logger.info(f"Converted {txt_file.name} -> {dest_file}")
        converted += 1

    # Log already-correct .json files (skip them)
    existing_json = list(reports_path.glob("*.json"))
    if existing_json:
        logger.info(f"Skipped {len(existing_json)} already-converted .json file(s)")

    logger.info(f"Conversion complete: {converted} file(s) converted")
    return converted


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(description="Convert raw .txt report files to .json format")
    parser.add_argument("--reports_dir", required=True, help="Directory containing .txt report files")
    parser.add_argument("--output_dir", default=None, help="Output directory for .json files (default: in-place)")
    args = parser.parse_args()

    count = check_and_convert_reports(args.reports_dir, args.output_dir)
    print(f"Converted {count} report(s).")
