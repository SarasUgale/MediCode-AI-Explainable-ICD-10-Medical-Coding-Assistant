import re

import pandas as pd
import pdfplumber
from tqdm import tqdm

from app.core.config import ICD10_STRUCTURED_CSV, PDF_DATASET_DIR
from scripts.step3_extract_notes import extract_notes


PDF_PATH = PDF_DATASET_DIR / "Icd10.pdf"
CHAPTER_PATTERN = re.compile(r"^Chapter\s+\d+", re.IGNORECASE)
BLOCK_PATTERN = re.compile(r"^[A-Z]\d{2}-[A-Z]\d{2}")
CATEGORY_PATTERN = re.compile(r"^[A-Z]\d{2}\s+")
SUBCATEGORY_PATTERN = re.compile(r"^[A-Z]\d{2}\.\d+")

NOTES_MAP = {item["code"]: item for item in extract_notes()}


def build_csv():
    rows = []
    current_chapter = None
    current_block = None
    current_category_code = None
    current_category_name = None

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_num in tqdm(range(len(pdf.pages)), desc="Building CSV"):
            text = pdf.pages[page_num].extract_text()
            if not text:
                continue

            for line in [line.strip() for line in text.split("\n") if line.strip()]:
                if CHAPTER_PATTERN.match(line):
                    current_chapter = line
                    current_block = None
                    current_category_code = None
                    continue

                if BLOCK_PATTERN.match(line):
                    current_block = line
                    current_category_code = None
                    continue

                if CATEGORY_PATTERN.match(line) and not SUBCATEGORY_PATTERN.match(line):
                    parts = line.split(" ", 1)
                    current_category_code = parts[0]
                    current_category_name = parts[1] if len(parts) > 1 else ""
                    continue

                if SUBCATEGORY_PATTERN.match(line):
                    parts = line.split(" ", 1)
                    sub_code = parts[0]
                    sub_name = parts[1] if len(parts) > 1 else ""
                    notes = NOTES_MAP.get(sub_code, {})

                    rows.append(
                        {
                            "chapter": current_chapter,
                            "block": current_block,
                            "category_code": current_category_code,
                            "category_name": current_category_name,
                            "subcategory_code": sub_code,
                            "subcategory_name": sub_name,
                            "includes": " | ".join(notes.get("includes", [])),
                            "excludes1": " | ".join(notes.get("excludes1", [])),
                            "excludes2": " | ".join(notes.get("excludes2", [])),
                            "code_first": " | ".join(notes.get("code_first", [])),
                            "use_additional_code": " | ".join(
                                notes.get("use_additional_code", [])
                            ),
                        }
                    )

    ICD10_STRUCTURED_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ICD10_STRUCTURED_CSV, index=False)


if __name__ == "__main__":
    build_csv()
