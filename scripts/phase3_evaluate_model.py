import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from app.core.config import ICD10_STRUCTURED_CSV, OUTPUT_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from scripts.phase2_step3_faiss_search import search_icd


df = pd.read_csv(ICD10_STRUCTURED_CSV)
df.columns = df.columns.str.strip().str.lower()
df = df.dropna(subset=["subcategory_name", "subcategory_code"]).sample(
    20, random_state=42
)

test_cases = list(zip(df["subcategory_name"], df["subcategory_code"]))
top_k_range = list(range(1, 11))

precision_k = []
recall_k = []
ndcg_k = []
mrr_scores = []
latencies = []
similarity_matrix = []


def ndcg_at_k(predicted, true, k):
    for index, code in enumerate(predicted[:k]):
        if code == true:
            return 1 / np.log2(index + 2)
    return 0


def reciprocal_rank(predicted, true):
    for index, code in enumerate(predicted):
        if code == true:
            return 1 / (index + 1)
    return 0


precomputed_results = {}
for query, _ in test_cases:
    start_time = time.time()
    results = search_icd(query, top_k=20)
    precomputed_results[query] = results
    latencies.append((time.time() - start_time) * 1000)

for k in top_k_range:
    hits = 0
    precision_sum = 0
    ndcg_sum = 0
    mrr_sum = 0

    for query, true_code in test_cases:
        predicted_codes = [result["code"] for result in precomputed_results[query]]
        if true_code in predicted_codes[:k]:
            hits += 1
            precision_sum += 1 / k

        ndcg_sum += ndcg_at_k(predicted_codes, true_code, k)
        mrr_sum += reciprocal_rank(predicted_codes, true_code)

    total_cases = len(test_cases)
    recall_k.append(hits / total_cases)
    precision_k.append(precision_sum / total_cases)
    ndcg_k.append(ndcg_sum / total_cases)
    mrr_scores.append(mrr_sum / total_cases)

for query, _ in test_cases[:20]:
    similarity_matrix.append(
        [result.get("score", 0) for result in precomputed_results[query][:20]]
    )

OUTPUT_DIR.mkdir(exist_ok=True)
sim_matrix = np.array(similarity_matrix)

plt.figure()
plt.plot(top_k_range, precision_k, marker="o", label="Precision")
plt.plot(top_k_range, recall_k, marker="o", label="Recall")
plt.title("Precision vs Recall (Top-K)")
plt.xlabel("K")
plt.ylabel("Score")
plt.legend()
plt.grid(True)
plt.savefig(OUTPUT_DIR / "precision_recall_curve.png")

plt.figure()
plt.bar([f"@{k}" for k in top_k_range], ndcg_k)
plt.title("nDCG@K Scores")
plt.xticks(rotation=45)
plt.grid(axis="y")
plt.savefig(OUTPUT_DIR / "ndcg_bar_chart.png")

plt.figure()
plt.plot(top_k_range, mrr_scores, marker="o")
plt.title("MRR Scores")
plt.xlabel("K")
plt.ylabel("MRR")
plt.grid(True)
plt.savefig(OUTPUT_DIR / "mrr_curve.png")

plt.figure(figsize=(10, 6))
sns.heatmap(sim_matrix, cmap="viridis")
plt.title("Similarity Heatmap")
plt.xlabel("Top Retrieved Codes")
plt.ylabel("Queries")
plt.savefig(OUTPUT_DIR / "similarity_heatmap.png")

plt.figure()
plt.hist(latencies, bins=10)
plt.title("Latency Distribution (ms)")
plt.xlabel("Latency (ms)")
plt.ylabel("Frequency")
plt.grid(True)
plt.savefig(OUTPUT_DIR / "latency_histogram.png")
