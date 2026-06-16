import json
import re

from app.core.config import MEDICAL_VOCABULARY_PATH

try:
    import spacy
except ImportError:
    spacy = None


MEDICAL_VOCABULARY = set()
if MEDICAL_VOCABULARY_PATH.exists():
    with MEDICAL_VOCABULARY_PATH.open("r", encoding="utf-8") as file:
        MEDICAL_VOCABULARY = set(json.load(file))

VOCAB_TOKENS = {
    token.lower().strip()
    for term in MEDICAL_VOCABULARY
    for token in term.split()
    if len(token.strip()) > 3
}

_med7_model = None
_med7_attempted = False


def _get_med7_model():
    global _med7_model, _med7_attempted

    if _med7_attempted:
        return _med7_model

    _med7_attempted = True
    if spacy is None:
        return None

    try:
        _med7_model = spacy.load("en_core_med7_lg")
    except Exception:
        _med7_model = None

    return _med7_model


def _normalize_text(text: str) -> str:
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def _clean_candidate(candidate: str) -> str:
    candidate = candidate.lower()
    candidate = candidate.strip(" -:;,.")
    candidate = re.sub(r"^[\(\[]?\d+[\)\].:-]?\s*", "", candidate)
    candidate = re.sub(r"\s{2,}", " ", candidate)
    return candidate.strip()


def _is_icd_related(candidate: str) -> bool:
    candidate = candidate.lower().strip()

    blocked_words = {
        "tablet",
        "tab",
        "capsule",
        "cap",
        "mg",
        "ml",
        "dose",
        "daily",
        "twice",
        "hours",
        "days",
        "week",
        "weeks",
        "month",
        "months",
        "take",
        "give",
        "orally",
        "needed",
        "doctor",
        "hospital",
        "clinic",
        "patient",
        "male",
        "female",
        "follow",
        "advice",
        "prescription",
        "ceftriaxone",
        "azithromycin",
        "paracetamol",
        "injection",
        "date",
        "phone",
        "address",
        "consultation",
        "stat",
    }

    if any(word in candidate for word in blocked_words):
        return False

    bad_phrases = {
        "prevent",
        "partner",
        "protection",
        "treated",
        "follow up",
        "sexual activity",
        "sexually transmitted",
    }

    if any(phrase in candidate for phrase in bad_phrases):
        return False

    words = {word for word in candidate.split() if len(word) > 3}
    if not words:
        return False

    if len(words & VOCAB_TOKENS) >= 2:
        return True

    important_keywords = {
        "disease",
        "syndrome",
        "disorder",
        "gonorrhea",
        "gonococcal",
        "urethral",
        "gingivitis",
        "gastritis",
        "hypertension",
        "diabetes",
        "arthritis",
        "fibrosis",
        "ulcer",
        "fracture",
        "asthma",
        "migraine",
        "respiratory",
        "intestinal",
        "cardiac",
        "fever",
        "viral",
        "bacterial",
        "acute",
        "chronic",
    }

    return any(word in candidate for word in important_keywords)


def _extract_rule_based(text: str) -> list[str]:
    candidates = []
    for raw_line in _normalize_text(text).splitlines():
        line = _clean_candidate(raw_line)
        if line and _is_icd_related(line):
            candidates.append(line)
    return candidates


def _extract_med7(text: str) -> list[str]:
    model = _get_med7_model()
    if model is None:
        return []

    entities = []
    for entity in model(text).ents:
        candidate = _clean_candidate(entity.text)
        if candidate and _is_icd_related(candidate):
            entities.append(candidate)
    return entities


def _dedupe(items: list[str]) -> list[str]:
    seen = set()
    result = []
    for item in items:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def extract_medical_terms(text: str) -> list[str]:
    return _dedupe(_extract_rule_based(text) + _extract_med7(text))


def build_medical_text(text: str) -> str:
    return "\n".join(extract_medical_terms(text))


def get_extraction_method() -> str:
    return "med7+rules" if _get_med7_model() is not None else "rules_only"
