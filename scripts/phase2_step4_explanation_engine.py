import pandas as pd

from app.core.config import ICD10_STRUCTURED_CSV


if not ICD10_STRUCTURED_CSV.exists():
    raise FileNotFoundError(
        f"Required artifact not found: {ICD10_STRUCTURED_CSV}. Generate the structured ICD CSV before running explanations."
    )


df = pd.read_csv(ICD10_STRUCTURED_CSV)
df.set_index("subcategory_code", inplace=True)


def explain_icd(code: str):
    if code not in df.index:
        return {"error": f"ICD code {code} not found"}

    row = df.loc[code]
    category_code = row["category_code"]
    suffix = code.replace(category_code, "")

    return {
        "icd_code": code,
        "title": row["subcategory_name"],
        "chapter": {"name": row["chapter"]},
        "category": {
            "code": category_code,
            "name": row["category_name"],
        },
        "code_structure": {
            "parent_code": category_code,
            "parent_meaning": row["category_name"],
            "subcategory_suffix": suffix,
            "subcategory_meaning": row["subcategory_name"],
        },
        "clinical_notes": {
            "includes": row.get("includes", ""),
            "excludes1": row.get("excludes1", ""),
            "excludes2": row.get("excludes2", ""),
            "code_first": row.get("code_first", ""),
            "use_additional_code": row.get("use_additional_code", ""),
        },
    }
