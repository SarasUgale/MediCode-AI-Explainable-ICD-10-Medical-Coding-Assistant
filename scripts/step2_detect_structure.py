import re

import pdfplumber
from tqdm import tqdm

from app.core.config import PDF_DATASET_DIR


PDF_PATH = PDF_DATASET_DIR / "Icd10.pdf"
CHAPTER_PATTERN = re.compile(r"^Chapter\s+\d+", re.IGNORECASE)
BLOCK_PATTERN = re.compile(r"^[A-Z]\d{2}-[A-Z]\d{2}")
CATEGORY_PATTERN = re.compile(r"^[A-Z]\d{2}\s+[A-Za-z]")
SUBCATEGORY_PATTERN = re.compile(r"^[A-Z]\d{2}\.\d+")


def detect_structure():
    current_chapter = None
    current_block = None
    current_category = None

    with pdfplumber.open(PDF_PATH) as pdf:
        for page_num in tqdm(range(len(pdf.pages)), desc="Scanning pages"):
            text = pdf.pages[page_num].extract_text()
            if not text:
                continue

            for line in [line.strip() for line in text.split("\n") if line.strip()]:
                if CHAPTER_PATTERN.match(line):
                    current_chapter = line
                    current_block = None
                    current_category = None
                    print(f"CHAPTER -> {current_chapter}")
                    continue

                if BLOCK_PATTERN.match(line):
                    current_block = line
                    current_category = None
                    print(f"BLOCK -> {current_block}")
                    continue

                if CATEGORY_PATTERN.match(line) and not SUBCATEGORY_PATTERN.match(line):
                    current_category = line
                    print(f"CATEGORY -> {current_category}")
                    continue

                if SUBCATEGORY_PATTERN.match(line):
                    print(f"SUBCATEGORY -> {line}")


if __name__ == "__main__":
    detect_structure()
