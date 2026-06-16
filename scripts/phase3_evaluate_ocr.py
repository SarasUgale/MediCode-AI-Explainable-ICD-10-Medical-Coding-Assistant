import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from app.core.config import (
    OCR_DATASET_DIR,
    OCR_EVALUATION_RESULTS_CSV,
    OCR_GROUND_TRUTH_CSV,
)
from app.ingestion.ocr_ingestor import extract_text_from_image
from app.services.medical_ner import build_medical_text
from scripts.phase2_step3_faiss_search import search_icd


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT_DIR))

TOP_K = 5
gt_df = pd.read_csv(OCR_GROUND_TRUTH_CSV)

precision_scores = []
recall_scores = []
mrr_scores = []
ndcg_scores = []
latencies = []
top1_correct = 0
top3_correct = 0
top5_correct = 0
evaluation_logs = []


def precision_at_k(predicted, actual, k=5):
    return sum(1 for code in predicted[:k] if code == actual) / k


def recall_at_k(predicted, actual, k=5):
    return sum(1 for code in predicted[:k] if code == actual)


def reciprocal_rank(predicted, actual):
    for index, code in enumerate(predicted):
        if code == actual:
            return 1 / (index + 1)
    return 0


def ndcg_at_k(predicted, actual, k=5):
    for index, code in enumerate(predicted[:k]):
        if code == actual:
            return 1 / np.log2(index + 2)
    return 0


for _, row in gt_df.iterrows():
    image_path = OCR_DATASET_DIR / str(row["image"]).strip()
    true_icd = str(row["true_icd"]).strip()

    if not image_path.exists():
        continue

    raw_text = extract_text_from_image(image_path)
    query = build_medical_text(raw_text)
    if not query.strip():
        continue

    start_time = time.time()
    results = search_icd(query, top_k=TOP_K)
    latency = time.time() - start_time
    latencies.append(latency)

    predicted_codes = [str(result["code"]).strip() for result in results]
    precision_scores.append(precision_at_k(predicted_codes, true_icd, TOP_K))
    recall_scores.append(recall_at_k(predicted_codes, true_icd, TOP_K))
    mrr_scores.append(reciprocal_rank(predicted_codes, true_icd))
    ndcg_scores.append(ndcg_at_k(predicted_codes, true_icd, TOP_K))

    if predicted_codes and predicted_codes[0] == true_icd:
        top1_correct += 1
    if true_icd in predicted_codes[:3]:
        top3_correct += 1
    if true_icd in predicted_codes[:5]:
        top5_correct += 1

    evaluation_logs.append(
        {
            "image": image_path.name,
            "true_icd": true_icd,
            "predicted_top1": predicted_codes[0] if predicted_codes else "NONE",
            "top5_predictions": predicted_codes,
            "latency_sec": round(latency, 4),
            "query": query,
        }
    )

if evaluation_logs:
    pd.DataFrame(evaluation_logs).to_csv(OCR_EVALUATION_RESULTS_CSV, index=False)
