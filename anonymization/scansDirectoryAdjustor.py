import pydicom
import os
import re
import json
from fuzzywuzzy import process
import shutil


def load_report_data(text_files_dir, filename):
    """Load patient data from a report JSON file."""
    try:
        filepath = os.path.join(text_files_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            return {
                'patient_id': data.get('patient_id', 'Unknown'),
                'patient_name': data.get('patient_name', 'Unknown')
            }
    except Exception as e:
        return {'patient_id': 'Unknown', 'patient_name': 'Unknown'}


def scans_directory_adjustor(dicom_root_dir, text_files_dir, output_base_dir, text_file_pattern):
    """
    Adjusts and organizes DICOM scan directories to match corresponding text report files.
    Copies matched DICOM directories into a new organized output directory using patient identifiers
    extracted and matched from DICOM PatientID and text filenames.
    Unmatched files and directories are handled separately.

    Args:
        dicom_root_dir (str): Root directory containing nested DICOM study folders.
        text_files_dir (str): Directory containing text report files.
        output_base_dir (str): Directory where matched DICOM scan folders will be copied.
        text_file_pattern (re.Pattern): Regex pattern to parse IDs and prefixes from text filenames.
    """

    # Map text file IDs (extracted from filenames) to tuples of (filename, prefix part)
    text_id_map = {}
    for filename in os.listdir(text_files_dir):
        match = text_file_pattern.match(filename)
        if match:
            prefix = match.group(1)   # e.g. 'patient_5_'
            id_part = match.group(2)  # e.g. unique file identifier after prefix
            text_id_map[id_part] = (filename, prefix)

    def normalize_id(id_str):
        """
        Normalize ID strings by handling common OCR/typo errors.
        Handles: O→0, I/l→1, removes non-digits.
        Does NOT pad to fixed length to allow better fuzzy matching.
        """
        # Replace common OCR/typing errors
        id_str = str(id_str).upper()
        id_str = id_str.replace('O', '0').replace('o', '0')  # Letter O → digit 0
        id_str = id_str.replace('I', '1').replace('l', '1')  # Letter I/l → digit 1
        # Remove any remaining non-digit characters
        id_str = re.sub(r'[^0-9]', '', id_str)
        # Return as-is without padding to preserve length information
        return id_str if id_str else "UNKNOWN"

    # Apply normalization to text IDs for consistent matching
    normalized_text_ids = {normalize_id(k): (k, v) for k, v in text_id_map.items()}

    def extract_numeric_prefix(prefix):
        """
        Extract the first numeric part from a given prefix string, expected format like 'patient_5_'.
        Returns None if no numeric part found.
        """
        parts = prefix.strip('_').split('_')  # Split by underscore, e.g., ['patient','5']
        for part in parts:
            if part.isdigit():
                return part
        return None

    # Collect DICOM info tuples: (raw_patient_id, normalized_patient_id, patient_name, dicom_file_path, dicom_directory)
    dicom_info = []

    # Traverse the dicom_root_dir nested folders to locate DICOM files
    for first_level_dir in os.listdir(dicom_root_dir):
        first_level_path = os.path.join(dicom_root_dir, first_level_dir)
        if not os.path.isdir(first_level_path):
            continue
        for second_level_dir in os.listdir(first_level_path):
            second_level_path = os.path.join(first_level_path, second_level_dir)
            if not os.path.isdir(second_level_path):
                continue

            dicom_file = None
            # Find the first DICOM file in the second-level directory
            for filename in os.listdir(second_level_path):
                if filename.lower().endswith('.dcm'):
                    dicom_file = os.path.join(second_level_path, filename)
                    break

            # If a DICOM file is found, read patient ID and name from it
            if dicom_file:
                try:
                    ds = pydicom.dcmread(dicom_file)
                    patient_id_raw = str(ds.PatientID)      # Raw Patient ID from DICOM tag
                    patient_id_norm = normalize_id(patient_id_raw)  # Normalized for matching
                    patient_name = str(ds.get('PatientName', '')).strip()  # Extract patient name
                    dicom_info.append((patient_id_raw, patient_id_norm, patient_name, dicom_file, second_level_path))
                except Exception as e:
                    # Log any reading errors but continue processing other folders
                    print(f"Failed to read {dicom_file}: {e}")
            # Break after first valid DICOM directory inside first-level directory
            break

    # Sets of normalized IDs to facilitate matching
    dicom_ids_norm = {info[1] for info in dicom_info}  # info[1] is normalized_patient_id
    text_ids_norm = set(normalized_text_ids.keys())

    # Find exact matches of patient IDs between DICOM and text reports
    exact_matches = dicom_ids_norm.intersection(text_ids_norm)
    unmatched_dicom_ids = dicom_ids_norm - exact_matches
    unmatched_text_ids = text_ids_norm - exact_matches

    def calculate_match_score(dicom_id, dicom_name, text_id, threshold=70):
        """
        Calculate weighted match score combining ID and name similarity.
        Priority: 70% ID matching, 30% name matching.
        Uses multiple fuzzy algorithms for robust matching.
        Returns (best_text_id, score, name_used, all_candidates) or (None, None, None, []) if below threshold.
        """
        from fuzzywuzzy import fuzz
        
        best_match = None
        best_score = 0
        best_text_id = None
        all_candidates = []  # Store all candidates with scores
        
        print(f"  Comparing against {len(unmatched_text_ids - matched_text_ids)} available text reports...")
        
        for text_norm_id in unmatched_text_ids - matched_text_ids:
            orig_text_id, (text_filename, text_prefix) = normalized_text_ids[text_norm_id]
            
            # ID similarity (primary factor - 70% weight)
            # Use multiple algorithms and take the best score
            id_ratio = fuzz.ratio(dicom_id, text_norm_id)
            id_partial = fuzz.partial_ratio(dicom_id, text_norm_id)  # Good for substring matches
            id_token = fuzz.token_sort_ratio(dicom_id, text_norm_id)  # Good for reordered digits
            
            # Take the maximum of the three methods for more robust matching
            id_similarity = max(id_ratio, id_partial, id_token)
            
            # Name similarity (secondary factor - 30% weight)
            name_similarity = 0
            if dicom_name and orig_text_id:
                # Normalize names for comparison
                norm_dicom_name = dicom_name.lower().replace('.', '').replace('_', ' ')
                norm_text_name = orig_text_id.lower().replace('.', '').replace('_', ' ')
                name_similarity = max(
                    fuzz.ratio(norm_dicom_name, norm_text_name),
                    fuzz.partial_ratio(norm_dicom_name, norm_text_name)
                )
            
            # Weighted combined score
            combined_score = (id_similarity * 0.7) + (name_similarity * 0.3)
            
            # Special case: if ID similarity is very high (≥85%), accept it even if name doesn't match
            # This handles cases where IDs are near-identical but names differ (typos, formatting, etc.)
            effective_score = max(combined_score, id_similarity if id_similarity >= 85 else 0)
            
            print(f"    vs {text_filename} (ID: {text_norm_id}): ratio={id_ratio}, partial={id_partial}, token={id_token} → id_sim={id_similarity:.1f}, combined={combined_score:.1f}, effective={effective_score:.1f}")
            
            # Store this candidate
            all_candidates.append({
                'text_file': text_filename,
                'text_id': orig_text_id,
                'text_id_norm': text_norm_id,
                'id_similarity': id_similarity,
                'combined_score': combined_score,
                'effective_score': effective_score
            })
            
            if effective_score > best_score:
                best_score = effective_score
                best_match = text_norm_id
                best_text_id = orig_text_id
        
        # Sort candidates by score (highest first)
        all_candidates.sort(key=lambda x: x['effective_score'], reverse=True)
        
        print(f"  Best match score: {best_score:.1f} (threshold: {threshold})")
        
        if best_score >= threshold:
            return best_match, best_score, best_text_id, all_candidates
        return None, None, None, all_candidates
    
    def find_closest_match(missing_id, candidates, threshold=80):
        """
        Legacy function - Find the closest fuzzy match for missing_id in candidates.
        Returns a tuple (matched_id, score) or (None, None) if no sufficient match found.
        """
        filtered_candidates = [c for c in candidates if c != missing_id]
        if not filtered_candidates:
            return None, None
        match, score = process.extractOne(missing_id, filtered_candidates)
        if score >= threshold:
            return match, score
        return None, None

    # Make sure output directory exists
    os.makedirs(output_base_dir, exist_ok=True)

    def copy_dicom_dir_with_renamed(output_base, src_dir, new_dir_name):
        """
        Copies a DICOM source directory to the output base directory with new directory name.
        Skips copying if the target directory already exists.
        """
        dst_dir = os.path.join(output_base, new_dir_name)
        if os.path.exists(dst_dir):
            print(f"Directory {dst_dir} already exists. Skipping copy.")
            return
        shutil.copytree(src_dir, dst_dir)
        print(f"Copied directory {src_dir} to {dst_dir}")

    matched_text_ids = set()  # Track normalized text file IDs that have been matched
    fuzzy_matches = []  # Store fuzzy match details for review report
    exact_matches_list = []  # Store exact match details for summary
    unmatched_dicoms = []  # Store unmatched DICOM details
    all_matching_attempts = []  # Store ALL matching attempts for comprehensive review

    # Process exact matches first: copy DICOM dirs to output with patient-based directory names
    print("\n" + "="*80)
    print("PHASE 1: Processing Exact Matches")
    print("="*80)
    for raw_id, norm_id, patient_name, dicom_file, dicom_dir in dicom_info:
        if norm_id in exact_matches:
            id_part, (orig_filename, prefix) = normalized_text_ids[norm_id]

            numeric_prefix = extract_numeric_prefix(prefix)
            if numeric_prefix is None:
                numeric_prefix = id_part  # Fallback if no numeric prefix found
            new_dir_name = f"patient_{numeric_prefix}"

            copy_dicom_dir_with_renamed(output_base_dir, dicom_dir, new_dir_name)
            matched_text_ids.add(norm_id)
            
            # Store exact match details
            exact_matches_list.append({
                'dicom_id': raw_id,
                'dicom_name': patient_name,
                'text_file': orig_filename,
                'text_id': id_part,
                'patient_num': numeric_prefix
            })
            print(f"✓ Exact match: {raw_id} → {new_dir_name}")

    # Process unmatched DICOM IDs by attempting fuzzy matching to unmatched text files
    print("\n" + "="*80)
    print("PHASE 2: Processing Fuzzy Matches (Interactive Verification)")
    print("="*80)
    print(f"Unmatched DICOM count: {len(unmatched_dicom_ids)}")
    print(f"Available text IDs for matching: {len(unmatched_text_ids - matched_text_ids)}")
    print("\n⚠️  You will be asked to verify each fuzzy match before it's applied.\n")
    
    for raw_id, norm_id, patient_name, dicom_file, dicom_dir in dicom_info:
        if norm_id in unmatched_dicom_ids:
            print(f"\n{'='*60}")
            print(f"DICOM: {raw_id} | Name: {patient_name}")
            print(f"{'='*60}")
            
            match, score, matched_text_id, all_candidates = calculate_match_score(norm_id, patient_name, None, threshold=70)
            
            if match:
                id_part, (orig_filename, prefix) = normalized_text_ids[match]
                numeric_prefix = extract_numeric_prefix(prefix)
                if numeric_prefix is None:
                    numeric_prefix = id_part
                new_dir_name = f"patient_{numeric_prefix}"
                
                # Load report data to get patient name
                report_data = load_report_data(text_files_dir, orig_filename)
                report_patient_name = report_data.get('patient_name', 'Unknown')
                
                # Interactive verification
                confidence = "🟢 HIGH" if score >= 90 else "🟡 MEDIUM" if score >= 80 else "🔴 LOW"
                print(f"\n{confidence} CONFIDENCE MATCH ({score:.1f}%)")
                print(f"{'─'*60}")
                print(f"DICOM Scan:")
                print(f"  Patient ID:   {raw_id}")
                print(f"  Patient Name: {patient_name}")
                print(f"{'─'*60}")
                print(f"Report File:")
                print(f"  File:         {orig_filename}")
                print(f"  Patient ID:   {matched_text_id}")
                print(f"  Patient Name: {report_patient_name}")
                print(f"{'─'*60}")
                print(f"\nWill be saved as: {new_dir_name}")
                
                # Show alternative candidates if score is low
                if score < 85 and len(all_candidates) > 1:
                    print(f"\nAlternative candidates:")
                    for i, cand in enumerate(all_candidates[1:4], 2):  # Show next 3
                        print(f"  {i}. {cand['text_file']} (score: {cand['effective_score']:.1f}%)")
                
                response = input(f"\n✓ Accept this match? [Y/n/skip/quit]: ").strip().lower()
                
                if response == 'quit' or response == 'q':
                    print("\n⚠️  Matching interrupted by user.")
                    break
                elif response == 'skip' or response == 's':
                    print(f"⏭️  Skipped - saved as unmatched_patient_{raw_id}")
                    new_dir_name = f"unmatched_patient_{raw_id}"
                    copy_dicom_dir_with_renamed(output_base_dir, dicom_dir, new_dir_name)
                    unmatched_dicoms.append({
                        'dicom_id': raw_id,
                        'dicom_id_norm': norm_id,
                        'dicom_name': patient_name,
                        'saved_as': new_dir_name
                    })
                elif response == 'n' or response == 'no':
                    # Allow manual selection from candidates
                    print("\nAvailable candidates:")
                    for i, cand in enumerate(all_candidates[:10], 1):
                        print(f"  {i}. {cand['text_file']} (ID: {cand['text_id']}, score: {cand['effective_score']:.1f}%)")
                    print(f"  0. Mark as unmatched")
                    
                    choice = input("\nSelect number (or 0 for unmatched): ").strip()
                    if choice.isdigit() and int(choice) > 0 and int(choice) <= len(all_candidates[:10]):
                        selected = all_candidates[int(choice)-1]
                        match = selected['text_id_norm']
                        id_part, (orig_filename, prefix) = normalized_text_ids[match]
                        numeric_prefix = extract_numeric_prefix(prefix)
                        new_dir_name = f"patient_{numeric_prefix}"
                        
                        copy_dicom_dir_with_renamed(output_base_dir, dicom_dir, new_dir_name)
                        matched_text_ids.add(match)
                        fuzzy_matches.append({
                            'dicom_id': raw_id, 'dicom_id_norm': norm_id, 'dicom_name': patient_name,
                            'text_id': selected['text_id'], 'text_id_norm': match, 'text_file': orig_filename,
                            'patient_num': numeric_prefix, 'score': selected['effective_score'],
                            'confidence': 'MANUAL'
                        })
                        print(f"✓ Manually matched to {new_dir_name}")
                    else:
                        new_dir_name = f"unmatched_patient_{raw_id}"
                        copy_dicom_dir_with_renamed(output_base_dir, dicom_dir, new_dir_name)
                        unmatched_dicoms.append({
                            'dicom_id': raw_id, 'dicom_id_norm': norm_id,
                            'dicom_name': patient_name, 'saved_as': new_dir_name
                        })
                        print(f"✓ Saved as unmatched: {new_dir_name}")
                else:  # Default: accept (y, yes, or empty)
                    copy_dicom_dir_with_renamed(output_base_dir, dicom_dir, new_dir_name)
                    matched_text_ids.add(match)
                    fuzzy_matches.append({
                        'dicom_id': raw_id, 'dicom_id_norm': norm_id, 'dicom_name': patient_name,
                        'text_id': matched_text_id, 'text_id_norm': match, 'text_file': orig_filename,
                        'patient_num': numeric_prefix, 'score': score,
                        'confidence': 'HIGH' if score >= 90 else 'MEDIUM' if score >= 80 else 'LOW'
                    })
                    print(f"✓ Matched and copied to {new_dir_name}")
                    
                # Store matching attempt for report
                all_matching_attempts.append({
                    'dicom_id': raw_id, 'dicom_id_norm': norm_id, 'dicom_name': patient_name,
                    'best_match': match, 'best_score': score if score else 0,
                    'best_text_id': matched_text_id, 'all_candidates': all_candidates
                })
            else:
                # No match found at all
                print(f"\n✗ No suitable match found (best score below 70%)")
                if all_candidates:
                    print(f"  Closest candidate: {all_candidates[0]['text_file']} ({all_candidates[0]['effective_score']:.1f}%)")
                
                new_dir_name = f"unmatched_patient_{raw_id}"
                copy_dicom_dir_with_renamed(output_base_dir, dicom_dir, new_dir_name)
                unmatched_dicoms.append({
                    'dicom_id': raw_id, 'dicom_id_norm': norm_id,
                    'dicom_name': patient_name, 'saved_as': new_dir_name
                })
                all_matching_attempts.append({
                    'dicom_id': raw_id, 'dicom_id_norm': norm_id, 'dicom_name': patient_name,
                    'best_match': None, 'best_score': 0, 'best_text_id': None, 'all_candidates': all_candidates
                })

    def rename_unmatched_text_files(text_files_dir, unmatched_text_ids, normalized_text_ids):
        """
        Rename unmatched text files by prefixing 'unmatched_' to their filenames,
        avoiding overwrites and indicating unmatched status.
        """
        for norm_id in unmatched_text_ids:
            orig_id, (filename, prefix) = normalized_text_ids[norm_id]
            old_path = os.path.join(text_files_dir, filename)
            new_filename = f"unmatched_{filename}"
            new_path = os.path.join(text_files_dir, new_filename)
            if os.path.exists(old_path):
                if not os.path.exists(new_path):  # Prevent overwriting existing files
                    os.rename(old_path, new_path)
                    print(f"Renamed unmatched text file {filename} to {new_filename}")
                else:
                    print(f"File {new_filename} already exists; skipping rename.")
            else:
                print(f"File {filename} does not exist; skipping rename.")

    # Determine text files still unmatched after matching process
    final_unmatched_text_ids = text_ids_norm - matched_text_ids
    
    # Collect unmatched report details
    unmatched_reports = []
    for utid in final_unmatched_text_ids:
        orig_id, (filename, _) = normalized_text_ids[utid]
        unmatched_reports.append({
            'text_file': filename,
            'text_id': orig_id,
            'text_id_norm': utid
        })

    print("\n" + "="*80)
    print("PHASE 3: Generating Match Review Reports")
    print("="*80)
    
    # Generate comprehensive summary report
    generate_complete_summary(output_base_dir, exact_matches_list, fuzzy_matches, 
                            unmatched_dicoms, unmatched_reports)
    
    # ALWAYS generate detailed matching analysis report
    generate_detailed_matching_report(output_base_dir, exact_matches_list, fuzzy_matches, 
                                     all_matching_attempts, unmatched_reports)
    
    # Generate detailed review report for fuzzy matches (if any)
    if fuzzy_matches:
        generate_match_report(output_base_dir, fuzzy_matches)
        print("⚠️  Fuzzy matches detected - review required!")
    else:
        print("✓ No fuzzy matches - all matches were exact!")
    
    print("\nFinal unmatched text file IDs:")
    for utid in final_unmatched_text_ids:
        orig_id, (filename, _) = normalized_text_ids[utid]
        print(f"  - {filename} (ID: {orig_id})")

    # Rename unmatched text files for clarity
    rename_unmatched_text_files(text_files_dir, final_unmatched_text_ids, normalized_text_ids)


def generate_detailed_matching_report(output_dir, exact_matches, fuzzy_matches, all_matching_attempts, unmatched_reports):
    """
    Generate a comprehensive matching analysis report showing ALL scores and candidates.
    This file is ALWAYS generated to show complete matching process.
    """
    report_path = os.path.join(output_dir, "DETAILED_MATCHING_ANALYSIS.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("DETAILED MATCHING ANALYSIS - ALL SCORES AND CANDIDATES\n")
        f.write("="*80 + "\n")
        f.write(f"Output Directory: {output_dir}\n")
        f.write("="*80 + "\n\n")
        
        f.write("INSTRUCTIONS:\n")
        f.write("This report shows ALL matching attempts with scores for every DICOM scan.\n")
        f.write("Review this to verify matches and identify potential false negatives.\n")
        f.write("Scores shown: ID similarity (0-100%), Combined score, Effective score\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # Exact Matches
        if exact_matches:
            f.write("✓ EXACT MATCHES (Perfect ID Match)\n")
            f.write("="*80 + "\n")
            for idx, match in enumerate(exact_matches, 1):
                f.write(f"{idx}. patient_{match['patient_num']} - EXACT MATCH (100%)\n")
                f.write(f"   DICOM ID:   {match['dicom_id']}\n")
                f.write(f"   DICOM Name: {match['dicom_name']}\n")
                f.write(f"   Report:     {match['text_file']}\n")
                f.write(f"   Status:     ✓ Paired successfully\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Fuzzy Matches with all candidates
        if fuzzy_matches:
            f.write("⚠ FUZZY MATCHES (Paired but requires verification)\n")
            f.write("="*80 + "\n")
            for idx, match in enumerate(sorted(fuzzy_matches, key=lambda x: x['score']), 1):
                confidence = "🟢 HIGH" if match['confidence'] == 'HIGH' else "🟡 MEDIUM" if match['confidence'] == 'MEDIUM' else "🔴 LOW"
                f.write(f"{idx}. patient_{match['patient_num']} - {confidence} ({match['score']:.1f}%)\n")
                f.write(f"   DICOM ID:   {match['dicom_id']} (normalized: {match['dicom_id_norm']})\n")
                f.write(f"   DICOM Name: {match['dicom_name']}\n")
                f.write(f"   \n")
                f.write(f"   MATCHED TO:\n")
                f.write(f"   Report:     {match['text_file']}\n")
                f.write(f"   Report ID:  {match['text_id']} (normalized: {match['text_id_norm']})\n")
                f.write(f"   \n")
                f.write(f"   Status:     ⚠️  VERIFY THIS MATCH MANUALLY\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Unmatched with all candidate scores
        if all_matching_attempts:
            f.write("✗ UNMATCHED DICOMs - ALL CANDIDATE SCORES\n")
            f.write("="*80 + "\n")
            for idx, attempt in enumerate(all_matching_attempts, 1):
                f.write(f"{idx}. unmatched_patient_{attempt['dicom_id']}\n")
                f.write(f"   DICOM ID:   {attempt['dicom_id']} (normalized: {attempt['dicom_id_norm']})\n")
                f.write(f"   DICOM Name: {attempt['dicom_name']}\n")
                f.write(f"   \n")
                f.write(f"   Best Score: {attempt['best_score']:.1f}% (threshold: 70%)\n")
                f.write(f"   \n")
                if attempt['all_candidates']:
                    f.write(f"   ALL CANDIDATES CONSIDERED:\n")
                    for rank, candidate in enumerate(attempt['all_candidates'][:5], 1):  # Show top 5
                        f.write(f"   {rank}. {candidate['text_file']}\n")
                        f.write(f"      Report ID:     {candidate['text_id']} (normalized: {candidate['text_id_norm']})\n")
                        f.write(f"      ID Similarity: {candidate['id_similarity']:.1f}%\n")
                        f.write(f"      Combined:      {candidate['combined_score']:.1f}%\n")
                        f.write(f"      Effective:     {candidate['effective_score']:.1f}%\n")
                        if candidate['effective_score'] >= 60:
                            f.write(f"      → CLOSE MATCH - Consider manual pairing\n")
                        f.write(f"\n")
                else:
                    f.write(f"   No candidates available\n")
                f.write(f"   Status:     ✗ No match above threshold\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Unmatched Reports
        if unmatched_reports:
            f.write("✗ UNMATCHED REPORTS (No DICOM found)\n")
            f.write("="*80 + "\n")
            for idx, report in enumerate(unmatched_reports, 1):
                f.write(f"{idx}. {report['text_file']}\n")
                f.write(f"   Report ID:  {report['text_id']} (normalized: {report['text_id_norm']})\n")
                f.write(f"   Status:     Renamed to unmatched_{report['text_file']}\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        f.write("="*80 + "\n")
        f.write("SUMMARY\n")
        f.write("="*80 + "\n")
        f.write(f"Total DICOMs processed:  {len(exact_matches) + len(fuzzy_matches) + len(all_matching_attempts)}\n")
        f.write(f"Exact matches:           {len(exact_matches)}\n")
        f.write(f"Fuzzy matches:           {len(fuzzy_matches)}\n")
        f.write(f"Unmatched DICOMs:        {len(all_matching_attempts)}\n")
        f.write(f"Unmatched reports:       {len(unmatched_reports)}\n")
        f.write("\n⚠️  Review all scores carefully before approving deletion\n")
    
    print(f"\n📄 Detailed matching analysis: {report_path}")
    print(f"   Contains ALL matching attempts with complete scoring details")
    print(f"\n⚠️  REVIEW THIS FILE - shows all candidates and scores!\n")


def generate_complete_summary(output_dir, exact_matches, fuzzy_matches, unmatched_dicoms, unmatched_reports):
    """
    Generate a comprehensive summary report of all matching results.
    This file should be reviewed before deleting original data.
    
    Args:
        output_dir (str): Directory where the report will be saved.
        exact_matches (list): List of exact match dictionaries.
        fuzzy_matches (list): List of fuzzy match dictionaries.
        unmatched_dicoms (list): List of unmatched DICOM dictionaries.
        unmatched_reports (list): List of unmatched report dictionaries.
    """
    report_path = os.path.join(output_dir, "MATCHING_SUMMARY.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("COMPLETE MATCHING SUMMARY - REVIEW BEFORE DELETION\n")
        f.write("="*80 + "\n")
        f.write(f"Output Directory: {output_dir}\n")
        f.write("="*80 + "\n\n")
        
        # Summary statistics
        f.write("SUMMARY STATISTICS\n")
        f.write("-" * 80 + "\n")
        f.write(f"Exact Matches:        {len(exact_matches)}\n")
        f.write(f"Fuzzy Matches:        {len(fuzzy_matches)}\n")
        f.write(f"Unmatched DICOMs:     {len(unmatched_dicoms)}\n")
        f.write(f"Unmatched Reports:    {len(unmatched_reports)}\n")
        f.write(f"Total Paired:         {len(exact_matches) + len(fuzzy_matches)}\n")
        f.write(f"Total Unmatched:      {len(unmatched_dicoms) + len(unmatched_reports)}\n")
        f.write("=" * 80 + "\n\n")
        
        # Exact Matches
        if exact_matches:
            f.write("✓ EXACT MATCHES (Perfect ID Match)\n")
            f.write("=" * 80 + "\n")
            for idx, match in enumerate(exact_matches, 1):
                f.write(f"{idx}. patient_{match['patient_num']}\n")
                f.write(f"   DICOM ID:   {match['dicom_id']}\n")
                f.write(f"   DICOM Name: {match['dicom_name']}\n")
                f.write(f"   Report:     {match['text_file']}\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Fuzzy Matches
        if fuzzy_matches:
            f.write("⚠ FUZZY MATCHES (Requires Manual Verification)\n")
            f.write("=" * 80 + "\n")
            for idx, match in enumerate(sorted(fuzzy_matches, key=lambda x: x['score']), 1):
                confidence_marker = "🔴" if match['confidence'] == 'LOW' else "🟡" if match['confidence'] == 'MEDIUM' else "🟢"
                f.write(f"{idx}. {confidence_marker} patient_{match['patient_num']} - {match['confidence']} ({match['score']:.1f}%)\n")
                f.write(f"   DICOM ID:   {match['dicom_id']} (norm: {match['dicom_id_norm']})\n")
                f.write(f"   DICOM Name: {match['dicom_name']}\n")
                f.write(f"   Report:     {match['text_file']}\n")
                f.write(f"   Report ID:  {match['text_id']} (norm: {match['text_id_norm']})\n")
                f.write(f"   ⚠️  VERIFY THIS MATCH BEFORE APPROVING DELETION\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Unmatched DICOMs
        if unmatched_dicoms:
            f.write("✗ UNMATCHED DICOM SCANS (No Corresponding Report Found)\n")
            f.write("=" * 80 + "\n")
            for idx, dicom in enumerate(unmatched_dicoms, 1):
                f.write(f"{idx}. {dicom['saved_as']}\n")
                f.write(f"   DICOM ID:   {dicom['dicom_id']} (normalized: {dicom['dicom_id_norm']})\n")
                f.write(f"   DICOM Name: {dicom['dicom_name']}\n")
                f.write(f"   Status:     Saved but no matching report\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Unmatched Reports
        if unmatched_reports:
            f.write("✗ UNMATCHED REPORTS (No Corresponding DICOM Scan Found)\n")
            f.write("=" * 80 + "\n")
            for idx, report in enumerate(unmatched_reports, 1):
                f.write(f"{idx}. {report['text_file']}\n")
                f.write(f"   Report ID:  {report['text_id']} (normalized: {report['text_id_norm']})\n")
                f.write(f"   Status:     Renamed to unmatched_{report['text_file']}\n")
                f.write("-" * 80 + "\n")
            f.write("\n")
        
        # Footer
        f.write("=" * 80 + "\n")
        f.write("NEXT STEPS\n")
        f.write("=" * 80 + "\n")
        f.write("1. Review all FUZZY MATCHES carefully\n")
        f.write("2. Check UNMATCHED items - may need manual pairing\n")
        f.write("3. Only proceed with cleanup after verification\n")
        f.write("4. See FUZZY_MATCHES_REVIEW.txt for detailed fuzzy match info\n")
        f.write("\n⚠️  DO NOT DELETE ORIGINAL DATA UNTIL EVERYTHING IS VERIFIED ⚠️\n")
    
    print(f"\n📄 Complete matching summary: {report_path}")
    print(f"   - {len(exact_matches)} exact, {len(fuzzy_matches)} fuzzy, {len(unmatched_dicoms) + len(unmatched_reports)} unmatched")
    print(f"\n⚠️  REVIEW THIS FILE BEFORE DELETING ORIGINAL DATA!\n")


def generate_match_report(output_dir, fuzzy_matches):
    """
    Generate a detailed match report for manual review of fuzzy matches.
    Creates a text file listing all non-perfect matches with confidence scores.
    
    Args:
        output_dir (str): Directory where the report will be saved.
        fuzzy_matches (list): List of dictionaries containing match details.
    """
    report_path = os.path.join(output_dir, "FUZZY_MATCHES_REVIEW.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("MANUAL REVIEW REQUIRED - Fuzzy Matches Report\n")
        f.write("="*80 + "\n")
        f.write(f"Generated: {os.path.basename(output_dir)}\n")
        f.write(f"Total Fuzzy Matches: {len(fuzzy_matches)}\n")
        f.write("="*80 + "\n\n")
        
        f.write("INSTRUCTIONS:\n")
        f.write("1. Review each match below carefully\n")
        f.write("2. Verify DICOM ID and Report ID correspond to the same patient\n")
        f.write("3. Check patient names if available\n")
        f.write("4. Matches with LOW confidence (<80%) require extra scrutiny\n")
        f.write("5. Only proceed with cleanup after approving all matches\n")
        f.write("\n" + "="*80 + "\n\n")
        
        # Sort by confidence (lowest first for easier review)
        sorted_matches = sorted(fuzzy_matches, key=lambda x: x['score'])
        
        for idx, match in enumerate(sorted_matches, 1):
            confidence_marker = "🔴" if match['confidence'] == 'LOW' else "🟡" if match['confidence'] == 'MEDIUM' else "🟢"
            
            f.write(f"Match #{idx} - {confidence_marker} {match['confidence']} CONFIDENCE\n")
            f.write("-" * 80 + "\n")
            f.write(f"Match Score:        {match['score']:.2f}%\n")
            f.write(f"\n")
            f.write(f"DICOM Scan Info:\n")
            f.write(f"  Patient ID:       {match['dicom_id']} (normalized: {match['dicom_id_norm']})\n")
            f.write(f"  Patient Name:     {match['dicom_name'] if match['dicom_name'] else 'N/A'}\n")
            f.write(f"\n")
            f.write(f"Report File Info:\n")
            f.write(f"  Text File:        {match['text_file']}\n")
            f.write(f"  Patient ID:       {match['text_id']} (normalized: {match['text_id_norm']})\n")
            f.write(f"\n")
            f.write(f"Action Taken:       Paired as patient_{match['patient_num']}\n")
            f.write(f"\n")
            f.write(f"Status:             [NEEDS MANUAL VERIFICATION]\n")
            f.write("=" * 80 + "\n\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("SUMMARY\n")
        f.write("="*80 + "\n")
        high_conf = sum(1 for m in fuzzy_matches if m['confidence'] == 'HIGH')
        med_conf = sum(1 for m in fuzzy_matches if m['confidence'] == 'MEDIUM')
        low_conf = sum(1 for m in fuzzy_matches if m['confidence'] == 'LOW')
        f.write(f"High Confidence (≥90%):    {high_conf}\n")
        f.write(f"Medium Confidence (80-89%): {med_conf}\n")
        f.write(f"Low Confidence (70-79%):    {low_conf}\n")
        f.write(f"\nTotal Fuzzy Matches:        {len(fuzzy_matches)}\n")
        f.write("\n⚠️  DO NOT DELETE ORIGINAL DATA UNTIL ALL MATCHES ARE VERIFIED ⚠️\n")
    
    print(f"\n📄 Match review report generated: {report_path}")
    print(f"   - Total fuzzy matches: {len(fuzzy_matches)}")
    print(f"   - High confidence: {high_conf}, Medium: {med_conf}, Low: {low_conf}")
    print(f"\n⚠️  IMPORTANT: Review this file before proceeding with cleanup!\n")


def rename_patient_name_in_dicom_dirs(root_dir):
    """
    For each patient directory inside root_dir, update PatientName in all DICOM files
    to the directory name and save the changes.

    Args:
        root_dir (str): Path containing patient subdirectories with DICOM files.
    """
    print("\n" + "="*80)
    print("PHASE 4: Updating DICOM Metadata (PatientName)")
    print("="*80)
    
    patient_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    total_dirs = len(patient_dirs)
    
    for idx, patient_dir in enumerate(patient_dirs, 1):
        patient_dir_path = os.path.join(root_dir, patient_dir)
        new_patient_name = patient_dir  # Use dir name as new PatientName
        
        dicom_files = [f for f in os.listdir(patient_dir_path) if f.lower().endswith('.dcm')]
        print(f"[{idx}/{total_dirs}] Updating {len(dicom_files)} DICOM files in {patient_dir}...", end=' ')
        
        updated_count = 0
        for filename in dicom_files:
            dicom_path = os.path.join(patient_dir_path, filename)
            try:
                ds = pydicom.dcmread(dicom_path)
                ds.PatientName = new_patient_name
                ds.save_as(dicom_path)
                updated_count += 1
            except Exception as e:
                print(f"\n  ✗ Error updating {filename}: {e}")
        
        print(f"✓ {updated_count} files updated")
    
    print(f"\n✓ Metadata update complete for {total_dirs} patient directories")


def cleanup_original_files(pdf_path, dicom_root_dir, output_base_dir=None, confirm=True):
    """
    Deletes original PDF and DICOM directories after successful processing.
    Checks for fuzzy match review file and requires explicit approval.

    Args:
        pdf_path: Path to original PDF directory
        dicom_root_dir: Path to original DICOM directory
        output_base_dir: Path to output directory (to check for review file)
        confirm: If True, asks for user confirmation before deletion
    """
    # Check for matching summary file
    if output_base_dir and os.path.exists(output_base_dir):
        summary_file = os.path.join(output_base_dir, "MATCHING_SUMMARY.txt")
        review_file = os.path.join(output_base_dir, "FUZZY_MATCHES_REVIEW.txt")
        
        # Check for summary file first
        if os.path.exists(summary_file):
            print("\n" + "="*80)
            print("⚠️  MATCHING SUMMARY FOUND - REVIEW REQUIRED")
            print("="*80)
            print(f"\nMatching summary file: {summary_file}")
            print("\nThis file contains:")
            print("  - All exact matches")
            print("  - All fuzzy matches (if any)")
            print("  - All unmatched DICOMs and reports")
            print("\n⚠️  You MUST review this file before deleting original data!")
            print("="*80)
            
            response = input("\nHave you reviewed the MATCHING_SUMMARY.txt file? (type 'YES' to confirm): ").strip()
            if response != "YES":
                print(f"\n❌ Cleanup cancelled. Please review {summary_file} first.")
                return
        
        # If fuzzy matches exist, require additional confirmation
        if os.path.exists(review_file):
            print("\n" + "="*80)
            print("⚠️  FUZZY MATCHES DETECTED - ADDITIONAL VERIFICATION")
            print("="*80)
            print(f"\nFuzzy match details: {review_file}")
            print(f"Contains {len([l for l in open(review_file, 'r').readlines() if 'Match #' in l])} fuzzy matches")
            print("\nHave you verified that all fuzzy-matched patient IDs are correct?")
            print("="*80)
            
            response = input("\nConfirm ALL fuzzy matches are verified? (type 'YES' to confirm): ").strip()
            if response != "YES":
                print("\n❌ Cleanup cancelled. Please verify fuzzy matches first.")
                return
    
    if confirm:
        print("\n" + "="*80)
        print("CLEANUP CONFIRMATION")
        print("="*80)
        print("\nThe following directories will be PERMANENTLY DELETED:")
        print(f"1. Original PDFs: {pdf_path}")
        print(f"2. Original DICOM scans: {dicom_root_dir}")
        print("\n⚠️  This action CANNOT be undone!\n")

        response = input("Proceed with deletion? (type 'DELETE' to confirm): ").strip()
        if response != "DELETE":
            print("\n✓ Cleanup cancelled. Original files preserved.")
            return


def rename_patient_name_in_dicom_dirs(root_dir):
    """
    For each patient directory inside root_dir, update PatientName in all DICOM files
    to the directory name and save the changes.

    Args:
        root_dir (str): Path containing patient subdirectories with DICOM files.
    """
    print("\n" + "="*80)
    print("PHASE 4: Updating DICOM Metadata (PatientName)")
    print("="*80)
    
    patient_dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
    total_dirs = len(patient_dirs)
    
    for idx, patient_dir in enumerate(patient_dirs, 1):
        patient_dir_path = os.path.join(root_dir, patient_dir)
        new_patient_name = patient_dir  # Use dir name as new PatientName
        
        dicom_files = [f for f in os.listdir(patient_dir_path) if f.lower().endswith('.dcm')]
        print(f"[{idx}/{total_dirs}] Updating {len(dicom_files)} DICOM files in {patient_dir}...", end=' ')
        
        updated_count = 0
        for filename in dicom_files:
            dicom_path = os.path.join(patient_dir_path, filename)
            try:
                ds = pydicom.dcmread(dicom_path)
                ds.PatientName = new_patient_name
                ds.save_as(dicom_path)
                updated_count += 1
            except Exception as e:
                print(f"\n  ✗ Error updating {filename}: {e}")
        
        print(f"✓ {updated_count} files updated")
    
    print(f"\n✓ Metadata update complete for {total_dirs} patient directories")


def cleanup_original_files(pdf_path, dicom_root_dir, output_base_dir=None, confirm=True):
    """
    Deletes original PDF and DICOM directories after successful processing.
    Checks for fuzzy match review file and requires explicit approval.

    Args:
        pdf_path: Path to original PDF directory
        dicom_root_dir: Path to original DICOM directory
        output_base_dir: Path to output directory (to check for review file)
        confirm: If True, asks for user confirmation before deletion
    """
    # Check for fuzzy match review file
    if output_base_dir and os.path.exists(output_base_dir):
        review_file = os.path.join(output_base_dir, "FUZZY_MATCHES_REVIEW.txt")
        if os.path.exists(review_file):
            print("\n" + "="*80)
            print("⚠️  FUZZY MATCHES DETECTED - REVIEW REQUIRED")
            print("="*80)
            print(f"\nA fuzzy match review file was found:")
            print(f"📄 {review_file}")
            print(f"\nThis file contains {len([l for l in open(review_file, 'r').readlines() if 'Match #' in l])} fuzzy matches that need verification.")
            print("\nPlease review this file carefully before deleting original data.")
            print("Ensure all patient ID matches are correct.")
            print("\n" + "="*80)
            
            response = input("\nHave you reviewed and approved ALL fuzzy matches? (type 'YES' to confirm): ").strip()
            if response != "YES":
                print("\n❌ Cleanup cancelled. Please review the fuzzy matches first.")
                print(f"   Review file: {review_file}")
                return
    
    if confirm:
        print("\n" + "="*80)
        print("CLEANUP CONFIRMATION")
        print("="*80)
        print("\nThe following directories will be PERMANENTLY DELETED:")
        print(f"1. Original PDFs: {pdf_path}")
        print(f"2. Original DICOM scans: {dicom_root_dir}")
        print("\n⚠️  This action CANNOT be undone!\n")

        response = input("Proceed with deletion? (type 'DELETE' to confirm): ").strip()
        if response != "DELETE":
            print("\n✓ Cleanup cancelled. Original files preserved.")
            return

    # Delete original PDFs (only PDF files, not the entire directory)
    try:
        if os.path.exists(pdf_path):
            shutil.rmtree(pdf_path)
            print(f"Deleted entire directory: {pdf_path}")
        else:
            print(f"Directory not found: {pdf_path}")
    except Exception as e:
        print(f"Error deleting PDF directory: {e}")

    # Delete original DICOM directory
    try:
        if os.path.exists(dicom_root_dir):
            shutil.rmtree(dicom_root_dir)
            print(f"Deleted directory: {dicom_root_dir}")
        else:
            print(f"Directory not found: {dicom_root_dir}")
    except Exception as e:
        print(f"Error deleting DICOM directory: {e}")


if __name__ == "__main__":
    # Example usage instructions and parameters.

    print("CT DICOM Directories Cleaner")
    print("=" * 40)
    print("Before running, make sure to:")
    print("1. Install required packages")
    print("2. Update dicom_root_dir,text_files_dir,output_base_dir and text_file_pattern paths in main()")
    print("3. Run: python scansDirectoryAdjustor.py")
    print()

    # Root directory containing labeled DICOM scan folders organized in nested directories
    dicom_root_dir = "/Volumes/Extreme SSD/labelled_scans"

    # Directory containing report text files
    text_files_dir = "/Volumes/Extreme SSD/labelled_reports/reports"

    # Output directory where matched patient scan folders will be copied and organized
    output_base_dir = "/Volumes/Extreme SSD/labelled_reports/patient_scans"

    # Regex pattern to parse text filenames, expecting format like 'patient_5_<ID>.txt'
    text_file_pattern = re.compile(r'(patient_\d+_)' + r'(.+)\.txt')

    scans_directory_adjustor(dicom_root_dir, text_files_dir, output_base_dir, text_file_pattern)
