import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CREDENTIALS_DIR = PROJECT_ROOT / "credentials"
GOOGLE_VISION_CREDENTIALS_PATH = CREDENTIALS_DIR / "google_vision_key.json"

RESOURCES_DIR = PROJECT_ROOT / "resources"
MEDICINE_LEXICON_PATH = RESOURCES_DIR / "medicine_lexicon.txt"
MEDICAL_VOCABULARY_PATH = RESOURCES_DIR / "medical_vocabulary.json"

OUTPUT_DIR = PROJECT_ROOT / "output"
EMBEDDINGS_DIR = OUTPUT_DIR / "embeddings"
ICD10_STRUCTURED_CSV = OUTPUT_DIR / "icd10_structured.csv"
ICD10_SEARCH_CORPUS_CSV = OUTPUT_DIR / "icd10_search_corpus.csv"
OCR_EVALUATION_RESULTS_CSV = OUTPUT_DIR / "ocr_evaluation_results.csv"

OCR_DATASET_DIR = PROJECT_ROOT / "ocr_dataset"
PDF_DATASET_DIR = PROJECT_ROOT / "pdf_dataset"
OCR_GROUND_TRUTH_CSV = PROJECT_ROOT / "ocr_ground_truth.csv"


def configure_google_credentials() -> str | None:
    existing_value = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if existing_value:
        return existing_value

    if GOOGLE_VISION_CREDENTIALS_PATH.exists():
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(
            GOOGLE_VISION_CREDENTIALS_PATH
        )
        return os.environ["GOOGLE_APPLICATION_CREDENTIALS"]

    return None
