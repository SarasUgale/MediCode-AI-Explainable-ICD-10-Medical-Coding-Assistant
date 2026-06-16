import pdfplumber

from app.core.config import PDF_DATASET_DIR


PDF_PATH = PDF_DATASET_DIR / "Icd10.pdf"


def check_pdf():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

    with pdfplumber.open(PDF_PATH) as pdf:
        first_page_text = pdf.pages[0].extract_text()
        if not first_page_text:
            raise ValueError("No text extracted from first page")
        return len(pdf.pages), first_page_text[:1385]


if __name__ == "__main__":
    total_pages, preview_text = check_pdf()
    print(f"PDF opened successfully with {total_pages} pages")
    print(preview_text)
