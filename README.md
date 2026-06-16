# ICD-10 Intelligent Search

This project provides an ICD-10 search workflow that supports:

- clinical text search
- OCR-based extraction from medical images
- semantic retrieval with PubMedBERT and FAISS
- ICD explanation output for the top match

## Project structure

- `app.py`: Streamlit app entrypoint
- `app/`: reusable OCR, config, and medical text services
- `scripts/`: data preparation, embedding, search, and evaluation scripts
- `resources/`: local lexicons and generated vocabulary
- `pdf_dataset/`: ICD source PDF input
- `ocr_dataset/`: OCR evaluation images

## Setup

1. Create and activate a virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Add your Google Vision service account key at `credentials/google_vision_key.json`, or set `GOOGLE_APPLICATION_CREDENTIALS` to your own path.
4. Generate the data artifacts if `output/` is empty:
   - `python scripts/step4_build_csv.py`
   - `python scripts/build_medical_vocabulary.py`
   - `python scripts/phase2_step2_generate_embeddings.py`
5. Run the app with `streamlit run app.py`.

## Notes for GitHub

- Secrets are ignored through `.gitignore`.
- Generated outputs and virtual environments are ignored.
- Paths are project-relative, so the code is portable across machines.
