import json

import pandas as pd

from app.core.config import ICD10_STRUCTURED_CSV, MEDICAL_VOCABULARY_PATH, MEDICINE_LEXICON_PATH


df = pd.read_csv(ICD10_STRUCTURED_CSV)
vocabulary = set()

for column in ["subcategory_name", "category_name"]:
    if column in df.columns:
        terms = (
            df[column].dropna().astype(str).str.lower().str.strip().tolist()
        )
        vocabulary.update(terms)

if MEDICINE_LEXICON_PATH.exists():
    medicines = [
        medicine.strip().lower()
        for medicine in MEDICINE_LEXICON_PATH.read_text(encoding="utf-8").splitlines()
        if medicine.strip()
    ]
    vocabulary.update(medicines)

with MEDICAL_VOCABULARY_PATH.open("w", encoding="utf-8") as file:
    json.dump(sorted(vocabulary), file, indent=2)
