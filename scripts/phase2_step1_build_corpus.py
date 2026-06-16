import pandas as pd

from app.core.config import ICD10_SEARCH_CORPUS_CSV, ICD10_STRUCTURED_CSV


def build_corpus():
    df = pd.read_csv(ICD10_STRUCTURED_CSV)
    corpus_rows = []

    for _, row in df.iterrows():
        parts = [
            f"{row['subcategory_code']} {row['subcategory_name']}",
            f"Category: {row['category_code']} {row['category_name']}",
            f"Chapter: {row['chapter']}",
        ]

        if pd.notna(row.get("includes")) and row["includes"]:
            parts.append(f"Includes: {row['includes']}")
        if pd.notna(row.get("excludes1")) and row["excludes1"]:
            parts.append(f"Excludes1: {row['excludes1']}")
        if pd.notna(row.get("excludes2")) and row["excludes2"]:
            parts.append(f"Excludes2: {row['excludes2']}")

        corpus_rows.append({"code": row["subcategory_code"], "text": ". ".join(parts)})

    pd.DataFrame(corpus_rows).to_csv(ICD10_SEARCH_CORPUS_CSV, index=False)


if __name__ == "__main__":
    build_corpus()
