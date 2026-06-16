import re
from collections import Counter

import faiss
import numpy as np
import pandas as pd
import torch
from rapidfuzz import fuzz
from transformers import AutoModel, AutoTokenizer

from app.core.config import EMBEDDINGS_DIR, ICD10_STRUCTURED_CSV


EMBEDDINGS_PATH = EMBEDDINGS_DIR / "pubmedbert_embeddings.npy"
CODES_PATH = EMBEDDINGS_DIR / "pubmedbert_codes.npy"
PUB_MODEL = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"


for required_path in [EMBEDDINGS_PATH, CODES_PATH, ICD10_STRUCTURED_CSV]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Required artifact not found: {required_path}. Generate the project data files before running the app."
        )


embeddings = np.load(EMBEDDINGS_PATH).astype("float32")
codes = np.load(CODES_PATH, allow_pickle=True)

df = pd.read_csv(ICD10_STRUCTURED_CSV)
df.columns = df.columns.str.strip().str.lower()
df.set_index("subcategory_code", inplace=True)

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
faiss.normalize_L2(embeddings)
index.add(embeddings)

pub_tokenizer = AutoTokenizer.from_pretrained(PUB_MODEL)
pub_model = AutoModel.from_pretrained(PUB_MODEL).eval()


def normalize(text):
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.lower().strip())


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(
        mask.sum(dim=1), min=1e-9
    )


def get_embedding(text):
    encoded = pub_tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )

    with torch.no_grad():
        output = pub_model(**encoded)
        embedding = mean_pooling(output, encoded["attention_mask"]).numpy().astype(
            "float32"
        )

    faiss.normalize_L2(embedding)
    return embedding


def expand_query(query):
    query = normalize(query)
    expansions = {
        "scar": ["fibrosis", "keloid"],
        "fibrosis": ["scar"],
        "keloid": ["scar"],
    }

    tokens = query.split()
    expanded = set(tokens)
    for token in tokens:
        if token in expansions:
            expanded.update(expansions[token])

    return " ".join(expanded)


def compute_idf_weights(dataframe):
    word_counts = Counter()
    total_docs = len(dataframe)

    for name in dataframe["subcategory_name"]:
        for token in set(normalize(name).split()):
            word_counts[token] += 1

    return {
        word: np.log((total_docs + 1) / (count + 1))
        for word, count in word_counts.items()
    }


IDF_WEIGHTS = compute_idf_weights(df)


def semantic_search(query, top_k):
    embedding = get_embedding(query)
    scores, indices = index.search(embedding, (top_k + 50) * 20)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        code = codes[idx]
        row = df.loc[code]
        results.append(
            {
                "code": code,
                "name": row["subcategory_name"],
                "category": f"{row['category_code']} {row['category_name']}",
                "chapter": row["chapter"],
                "score": float(score),
                "model_used": "PubMedBERT",
            }
        )

    return results


def lexical_search(query, top_k=20):
    query = normalize(query)
    query_tokens = set(query.split())
    results = []

    for code, row in df.iterrows():
        name = normalize(row["subcategory_name"])
        name_tokens = set(name.split())

        overlap = len(query_tokens & name_tokens) / (len(query_tokens) + 1e-6)
        fuzzy_score = fuzz.token_sort_ratio(query, name) / 100
        score = 0.7 * overlap + 0.3 * fuzzy_score

        if score > 0.3:
            results.append(
                {
                    "code": code,
                    "name": row["subcategory_name"],
                    "category": f"{row['category_code']} {row['category_name']}",
                    "chapter": row["chapter"],
                    "score": score,
                    "model_used": "Lexical",
                }
            )

    return sorted(results, key=lambda item: item["score"], reverse=True)[:top_k]


def merge_results(semantic_results, lexical_results):
    seen = set()
    merged = []

    for result in semantic_results + lexical_results:
        if result["code"] not in seen:
            merged.append(result)
            seen.add(result["code"])

    return merged


def rerank(query, results):
    query = normalize(query)
    query_tokens = set(query.split())
    reranked = []

    for result in results:
        name = normalize(result["name"])
        name_tokens = set(name.split())

        overlap_score = 0
        max_possible = 0
        for token in query_tokens:
            weight = IDF_WEIGHTS.get(token, 0)
            max_possible += weight
            if token in name_tokens:
                overlap_score += weight

        overlap_score = overlap_score / max_possible if max_possible > 0 else 0
        fuzzy_score = fuzz.partial_ratio(query, name) / 100
        lexical_overlap = len(query_tokens & name_tokens) / (len(query_tokens) + 1e-6)
        lexical_boost = 0.15 if lexical_overlap > 0 else 0
        token_penalty = 0.05 if overlap_score == 0 else 0

        final_score = (
            0.40 * result["score"]
            + 0.30 * overlap_score
            + 0.20 * fuzzy_score
            + lexical_boost
            - token_penalty
        )

        if query_tokens.issubset(name_tokens):
            final_score += 0.05

        result["final_score"] = min(final_score, 1.0)
        reranked.append(result)

    return sorted(reranked, key=lambda item: item["final_score"], reverse=True)


def domain_filter(results, top_k, anchor_chapter=None):
    if not results:
        return []

    main_chapter = anchor_chapter if anchor_chapter else results[0]["chapter"]
    filtered = []

    for result in results:
        chapter_value = result["chapter"]
        if hasattr(chapter_value, "iloc"):
            chapter_value = chapter_value.iloc[0]
        if str(chapter_value) == str(main_chapter):
            filtered.append(result)

    if len(filtered) >= top_k:
        return filtered[:top_k]

    return results[:top_k]


def search_icd(query, top_k=5):
    query_norm = normalize(query)
    expanded_query = expand_query(query_norm)

    best_match = None
    best_score = 0
    for code, row in df.iterrows():
        label = normalize(row["subcategory_name"])
        score = fuzz.ratio(query_norm, label)
        if score > best_score:
            best_score = score
            best_match = (code, row)

    if best_score >= 92 and best_match is not None:
        code, row = best_match
        main = {
            "code": code,
            "name": row["subcategory_name"],
            "category": f"{row['category_code']} {row['category_name']}",
            "chapter": row["chapter"],
            "score": 1.0,
            "model_used": "FuzzyMatch",
        }

        semantic = semantic_search(expanded_query, top_k + 50)
        lexical = lexical_search(query_norm)
        neighbors = merge_results(semantic, lexical)
        neighbors = [result for result in neighbors if result["code"] != code]
        neighbors = rerank(query_norm, neighbors)
        neighbors = domain_filter(neighbors, top_k - 1, anchor_chapter=row["chapter"])
        return [main] + neighbors

    semantic = semantic_search(expanded_query, top_k + 50)
    lexical = lexical_search(query_norm)
    results = merge_results(semantic, lexical)
    results = rerank(query_norm, results)
    return domain_filter(results, top_k)
