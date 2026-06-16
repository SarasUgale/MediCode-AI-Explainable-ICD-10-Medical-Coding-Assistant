# 🏥 MediCode AI

### Explainable ICD-10 Medical Coding Assistant

<p align="center">
  <strong>AI-powered clinical coding from text, PDFs, and handwritten prescriptions using Biomedical Language Models, Semantic Search, OCR, and Explainable AI.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-blue">
  <img src="https://img.shields.io/badge/Streamlit-Frontend-red">
  <img src="https://img.shields.io/badge/FastAPI-Backend-green">
  <img src="https://img.shields.io/badge/PubMedBERT-NLP-orange">
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-purple">
  <img src="https://img.shields.io/badge/Google%20Vision-OCR-yellow">
  <img src="https://img.shields.io/badge/License-MIT-lightgrey">
</p>

---

## 📌 Overview

**MediCode AI** is an Explainable AI system for automated ICD-10 medical coding from unstructured clinical data.

The platform combines:

* 🔍 Semantic retrieval using **PubMedBERT**
* 📄 OCR extraction from handwritten prescriptions
* 🧠 Medical entity extraction and normalization
* ⚡ FAISS-based vector search
* 📖 Explainable ICD recommendations
* 📊 Retrieval evaluation and benchmarking

Unlike traditional classification models, MediCode AI uses a **retrieval-based architecture**, making it easier to maintain, scalable to large ICD taxonomies, and naturally explainable.

---

## ✨ Key Features

### Clinical Text → ICD-10

Convert free-text clinical descriptions into ranked ICD-10 recommendations.

### Prescription Image → ICD-10

Upload handwritten prescriptions or medical notes and automatically:

1. Extract text using OCR
2. Identify clinically relevant entities
3. Retrieve matching ICD-10 codes
4. Generate coding explanations

### Explainable AI

Each prediction includes:

* ICD hierarchy
* Parent category
* Chapter information
* Includes / Excludes notes
* Coding guidance
* Similar codes

### Retrieval Evaluation

Built-in evaluation pipelines for:

* Recall@K
* Precision@K
* Mean Reciprocal Rank (MRR)
* nDCG
* OCR Accuracy

---

# 🏗 Architecture

```text
Clinical Input
(Text / PDF / Image)
        │
        ▼
OCR Layer
(Google Vision API)
        │
        ▼
Medical Entity Extraction
(NER + Rule-Based Filtering)
        │
        ▼
Text Normalization
        │
        ▼
PubMedBERT Embedding Generation
        │
        ▼
FAISS Vector Search
        │
        ▼
Top-K ICD Retrieval
        │
        ▼
Explanation Engine
        │
        ▼
User Dashboard
```

---

# 📂 Project Structure

```text
Complete project/
│
├── app.py
├── requirements.txt
├── ocr_ground_truth.csv
│
├── app/
│   ├── core/
│   ├── ingestion/
│   └── services/
│
├── scripts/
├── resources/
├── pdf_dataset/
├── ocr_dataset/
├── credentials/
└── output/
```

---

# ⚙️ Core Components

| Component                   | Description                      |
| --------------------------- | -------------------------------- |
| app.py                      | Streamlit user interface         |
| ocr_ingestor.py             | OCR pipeline using Google Vision |
| medical_ner.py              | Medical term extraction          |
| medicine_spell_corrector.py | Drug-name normalization          |
| faiss_search.py             | Semantic ICD retrieval           |
| explanation_engine.py       | ICD hierarchy explanation        |
| evaluate_model.py           | Retrieval benchmarking           |
| evaluate_ocr.py             | OCR evaluation                   |

---

# 🔄 Workflow

## 1. ICD Dataset Construction

The system starts from the official ICD-10 PDF and builds a structured searchable dataset.

```bash
step1_check_pdf.py
step2_detect_structure.py
step3_extract_notes.py
step4_build_csv.py
```

---

## 2. Search Corpus Generation

Creates retrieval-ready ICD records and vocabulary resources.

```bash
phase2_step1_build_corpus.py
build_medical_vocabulary.py
```

---

## 3. Embedding Generation

Generate semantic embeddings using PubMedBERT.

```bash
phase2_step2_generate_embeddings.py
```

---

## 4. Retrieval & Explanation

Retrieve and explain ICD recommendations.

```bash
phase2_step3_faiss_search.py
phase2_step4_explanation_engine.py
```

---

## 5. Evaluation

Benchmark retrieval and OCR quality.

```bash
phase3_evaluate_model.py
phase3_evaluate_ocr.py
```

---

# 🚀 Installation

## Clone Repository

```bash
git clone https://github.com/SarasUgale/MediCode-AI-Explainable-ICD-10-Medical-Coding-Assistant.git

cd MediCode-AI-Explainable-ICD-10-Medical-Coding-Assistant
```

## Create Environment

```bash
python -m venv venv
```

### Windows

```bash
venv\Scripts\activate
```

### Linux/macOS

```bash
source venv/bin/activate
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🔑 OCR Configuration

Place your Google Vision credentials file:

```text
credentials/google_vision_key.json
```

Or configure:

```bash
GOOGLE_APPLICATION_CREDENTIALS=/path/to/key.json
```

---

# ▶️ Run the Application

```bash
streamlit run app.py
```

---

# 📥 Supported Inputs

### Text Input

```text
Patient presents with acute gastritis,
epigastric pain and nausea.
```

### Image Input

* Prescriptions
* Clinical notes
* Discharge summaries
* Medical reports

---

# 📖 Explainability Output

For each recommendation the system displays:

* ICD Code
* Description
* Parent Category
* Chapter Information
* Includes Notes
* Excludes1
* Excludes2
* Code First Guidance
* Additional Code Guidance


---

# 🧪 Tech Stack

### AI / NLP

* PubMedBERT
* FAISS
* Medical NER
* Semantic Retrieval

### Backend

* Python
* Streamlit

### OCR

* Google Vision API

### Data Science

* Pandas
* NumPy
* Scikit-learn
* Matplotlib

---

# ⚠️ Disclaimer

MediCode AI is intended for research, educational, and clinical decision-support purposes only.

The generated ICD recommendations should always be reviewed and validated by qualified medical coding professionals before clinical, regulatory, or billing use.

---

# 👩‍💻 Author

**Saras Ugale**

B.Tech Artificial Intelligence

Explainable AI for Clinical Text-to-ICD-10 Mapping Using Biomedical Language Models

---

⭐ If you find this project useful, consider starring the repository.
