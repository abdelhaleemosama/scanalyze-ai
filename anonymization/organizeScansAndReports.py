import argparse
import re

try:
	from .extractReportData import extract_report_data
	from .scansDirectoryAdjustor import (
		scans_directory_adjustor,
		rename_patient_name_in_dicom_dirs,
		cleanup_original_files,
	)
except ImportError:
	# Allow direct script execution: python anonymization/organizeScansAndReports.py
	from extractReportData import extract_report_data
	from scansDirectoryAdjustor import (
		scans_directory_adjustor,
		rename_patient_name_in_dicom_dirs,
		cleanup_original_files,
	)


def run_pipeline(
	pdf_path: str,
	reports_output_path: str,
	dicom_root_dir: str,
	output_base_dir: str,
	cleanup: bool = False,
):
	"""Run the anonymization pipeline end-to-end."""
	text_file_pattern = re.compile(r"(patient_\d+_)" + r"(.+)\.txt")

	# 1) Extract report data from PDFs into patient_<N>_<patientID>.txt files.
	extract_report_data(pdf_path, reports_output_path)
	print(f"\nProcessing complete. All reports have been saved to '{reports_output_path}'.")

	# 2) Match/copy DICOM scan folders to patient_<N> using report IDs.
	scans_directory_adjustor(
		dicom_root_dir,
		reports_output_path,
		output_base_dir,
		text_file_pattern,
	)

	# 3) Update PatientName inside copied DICOM files to anonymized folder names.
	rename_patient_name_in_dicom_dirs(output_base_dir)

	# 4) Optionally cleanup original sources after manual review.
	if cleanup:
		cleanup_original_files(pdf_path, dicom_root_dir, output_base_dir, confirm=True)


def _parse_args():
	parser = argparse.ArgumentParser(description="Run the anonymization pipeline")
	parser.add_argument("--pdf_path", required=True, help="Directory containing source PDF reports")
	parser.add_argument("--reports_output_path", required=True, help="Directory to write extracted report txt files")
	parser.add_argument("--dicom_root_dir", required=True, help="Directory containing original labeled DICOM folders")
	parser.add_argument("--output_base_dir", required=True, help="Directory to write anonymized patient scan folders")
	parser.add_argument(
		"--cleanup",
		action="store_true",
		help="If set, cleanup_original_files is executed after processing",
	)
	return parser.parse_args()


if __name__ == "__main__":
	args = _parse_args()
	run_pipeline(
		pdf_path=args.pdf_path,
		reports_output_path=args.reports_output_path,
		dicom_root_dir=args.dicom_root_dir,
		output_base_dir=args.output_base_dir,
		cleanup=args.cleanup,
	)