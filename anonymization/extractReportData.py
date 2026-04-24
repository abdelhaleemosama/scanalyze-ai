import os
import re
import json

# Note: You will need to install the PyPDF2 library.
# You can do this by running 'pip install PyPDF2' in your terminal.
try:
    import PyPDF2
except ImportError:
    print("PyPDF2 is not installed. Please install it using: pip install PyPDF2")
    PyPDF2 = None

def extract_report_data(directory_path, output_directory_path):
    """
    Extracts medical information from PDF reports and saves it to text files.

    Args:
        directory_path: The absolute path to the directory containing the PDF reports.
        output_directory_path: The path to the directory where output files will be saved.
    """
    if not PyPDF2:
        print("Cannot proceed without PyPDF2 installed.")
        return

    # Create the output directory if it doesn't exist
    if not os.path.exists(output_directory_path):
        os.makedirs(output_directory_path)

    def get_start_patient_number(output_dir):
        """Checks the output directory to find the last patient number used."""
        max_num = 0
        try:
            for f in os.listdir(output_dir):
                if f.startswith('patient_') and f.endswith('.txt'):
                    # Updated regex to handle the new file naming convention
                    match = re.search(r'patient_(\d+)_.*\.txt', f)
                    if match:
                        num = int(match.group(1))
                        if num > max_num:
                            max_num = num
        except FileNotFoundError:
            pass # Directory might not exist yet
        return max_num + 1

    def extract_bullet_points(text):
        """Extract bullet points if present, otherwise return cleaned text."""
        if not text:
            return ""
        
        # Remove common Unicode bullet characters
        bullet_chars = ['\uf0d8', '\uf0b7', '\uf0a7', '\uf076', '\u2022', '\u2023', '\u25cf', '\u25e6', '\u2043', '•', '◦', '●', '○']
        cleaned_text = text
        for bullet in bullet_chars:
            cleaned_text = cleaned_text.replace(bullet, '')
        
        bullet_pattern = r"^\s*[\*\-]\s*(.*)"
        lines = cleaned_text.strip().split('\n')
        bullet_points = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            match = re.match(bullet_pattern, line)
            if match:
                bullet_points.append(match.group(1).strip())
            else:
                bullet_points.append(line)
        
        return "\n".join(bullet_points)

    def sanitize_filename(name):
        """Removes characters that are invalid for filenames."""
        return re.sub(r'[^a-zA-Z0-9_\-]', '', name)

    patient_counter = get_start_patient_number(output_directory_path)

    pdf_files = sorted([f for f in os.listdir(directory_path) if f.lower().endswith('.pdf') and not f.startswith('._')])

    for filename in pdf_files:
        file_path = os.path.join(directory_path, filename)
        try:
            with open(file_path, 'rb') as pdf_file:
                pdf_reader = PyPDF2.PdfReader(pdf_file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text()

                # Extract patient ID for the filename
                patient_id_match = re.search(r"\b(?:patient\s*)?id\s*:\s*([^\r\n]+)", text, re.IGNORECASE)
                patient_id = patient_id_match.group(1).strip() if patient_id_match else "UnknownID"
                sanitized_patient_id = sanitize_filename(patient_id)

                # Extract patient name (could be Arabic or English)
                # Try common patterns: "Name:", "Patient Name:", "اسم المريض:", "الاسم:"
                patient_name_match = re.search(
                    r"(?:patient\s*)?name\s*:\s*([^\r\n:]+?)(?:\s*(?:ID|id|Id)\s*:|$)|"  # English: Name: or Patient Name:
                    r"اسم\s*(?:المريض)?\s*:\s*([^\r\n:]+?)(?:\s*(?:ID|id|Id|رقم)\s*:|$)|"    # Arabic: اسم المريض: or اسم:
                    r"الاسم\s*:\s*([^\r\n:]+?)(?:\s*(?:ID|id|Id|رقم)\s*:|$)",                 # Arabic: الاسم:
                    text, re.IGNORECASE
                )
                if patient_name_match:
                    # Get the first non-None group
                    patient_name = next((g.strip() for g in patient_name_match.groups() if g), "UnknownName")
                else:
                    patient_name = "UnknownName"

                # Extract findings (text between "findings:" and "opinion:")
                findings = re.search(r"\bfindings\s*:\s*([\s\S]*?)\bopinion\s*:", text, re.IGNORECASE)
                # Extract opinion (text after "opinion:" until end markers)
                opinion = re.search(r"\bopinion\s*:\s*([\s\S]*?)(?=\bregards\b|\bbest\b|\bsignature\b|\bdr\.|$)", text, re.IGNORECASE)

                findings_text = findings.group(1).strip() if findings else ""
                processed_findings = extract_bullet_points(findings_text)

                opinion_text = opinion.group(1).strip() if opinion else ""
                processed_opinion = extract_bullet_points(opinion_text)

                # Skip if either findings or opinion are empty
                if not processed_findings or not processed_opinion:
                    print(f"Skipped {filename}: Missing {'findings' if not processed_findings else 'opinion'}")
                    continue

                # Prepare data for JSON output
                output_data = {
                    "patient_id": patient_id,
                    "patient_name": patient_name,
                    "findings": processed_findings,
                    "opinion": processed_opinion,
                }

                # Create the new filename and write to file
                output_filename = f"patient_{patient_counter}_{sanitized_patient_id}.txt"
                output_filepath = os.path.join(output_directory_path, output_filename)
                with open(output_filepath, 'w', encoding='utf-8') as f_out:
                    json.dump(output_data, f_out, indent=4, ensure_ascii=False)

                print(f"Successfully processed {filename} -> {output_filename}")
                patient_counter += 1

        except Exception as e:
            print(f"Error processing {filename}: {e}")

if __name__ == '__main__':
    # --- Example Usage ---
    # 1. Make sure you have PyPDF2 installed: pip install PyPDF2
    # 2. Replace 'YOUR_PDF_DIRECTORY_PATH' with the path to your PDF files.
    # 3. Set the desired output directory path.

    pdf_path = '/Volumes/Extreme SSD/labelled_reports'  # Existing Reports Directory
    output_path = '/Volumes/Extreme SSD/labelled_reports/reports' # Reports will be saved here

    if pdf_path != 'YOUR_PDF_DIRECTORY_PATH':
        extract_report_data(pdf_path, output_path)
        print(f"\nProcessing complete. All reports have been saved to the '{output_path}' directory.")
    else:
        print("Please replace 'YOUR_PDF_DIRECTORY_PATH' with the path to your PDFs.")
    pass


