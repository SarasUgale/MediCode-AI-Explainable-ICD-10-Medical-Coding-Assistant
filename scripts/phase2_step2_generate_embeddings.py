import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from app.core.config import EMBEDDINGS_DIR, ICD10_STRUCTURED_CSV


EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_PATH = EMBEDDINGS_DIR / "pubmedbert_embeddings.npy"
CODES_PATH = EMBEDDINGS_DIR / "pubmedbert_codes.npy"

MODEL_NAME = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
model.eval()


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output.last_hidden_state
    expanded_mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * expanded_mask, dim=1) / torch.clamp(
        expanded_mask.sum(dim=1), min=1e-9
    )


df = pd.read_csv(ICD10_STRUCTURED_CSV)
df.columns = df.columns.str.strip().str.lower()
df = df.dropna(subset=["subcategory_name", "subcategory_code"])

texts = df.apply(
    lambda row: f"{row['subcategory_name']} {row['category_name']} {row['chapter']}",
    axis=1,
).tolist()
codes = df["subcategory_code"].tolist()

embeddings = []
batch_size = 16

with torch.no_grad():
    for start in tqdm(range(0, len(texts), batch_size)):
        batch_texts = texts[start : start + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        encoded = {key: value.to(DEVICE) for key, value in encoded.items()}
        model_output = model(**encoded)
        batch_embeddings = mean_pooling(model_output, encoded["attention_mask"])
        embeddings.append(batch_embeddings.cpu().numpy())

np.save(EMBEDDINGS_PATH, np.vstack(embeddings).astype("float32"))
np.save(CODES_PATH, np.array(codes))
