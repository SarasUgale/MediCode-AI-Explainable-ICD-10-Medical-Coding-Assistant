import re

import pdfplumber
from tqdm import tqdm

from app.core.config import PDF_DATASET_DIR


PDF_PATH = PDF_DATASET_DIR / "Icd10.pdf"
CATEGORY_PATTERN = re.compile(r"^[A-Z]\d{2}\s+")
SUBCATEGORY_PATTERN = re.compile(r"^[A-Z]\d{2}\.\d+")
NOTE_HEADERS = {
    "Includes:": "includes",
    "Excludes1:": "excludes1",
    "Excludes2:": "excludes2",
    "Code first": "code_first",
    "Use additional code": "use_additional_code",
}


def extract_notes():
    current_notes = None
    active_note_key = None
    results = []

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_num in tqdm(range(len(pdf.pages)), desc="Extracting notes"):
            text = pdf.pages[page_num].extract_text()
            if not text:
                continue

            for line in [line.strip() for line in text.split("\n") if line.strip()]:
                if CATEGORY_PATTERN.match(line) or SUBCATEGORY_PATTERN.match(line):
                    if current_notes:
                        results.append(current_notes)

                    code = line.split()[0]
                    current_notes = {
                        "code": code,
                        "includes": [],
                        "excludes1": [],
                        "excludes2": [],
                        "code_first": [],
                        "use_additional_code": [],
                    }
                    active_note_key = None
                    continue

                matched_header = False
                for header, key in NOTE_HEADERS.items():
                    if line.startswith(header):
                        matched_header = True
                        if current_notes is None:
                            break

                        active_note_key = key
                        content = line.replace(header, "").strip()
                        if content:
                            current_notes[key].append(content)
                        break

                if matched_header:
                    continue

                if current_notes and active_note_key:
                    current_notes[active_note_key].append(line)

        if current_notes:
            results.append(current_notes)

    return results


if __name__ == "__main__":
    print(f"Extracted notes for {len(extract_notes())} ICD codes")
