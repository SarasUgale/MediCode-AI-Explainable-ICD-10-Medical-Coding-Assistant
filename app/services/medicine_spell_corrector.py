import re
from difflib import get_close_matches

from app.core.config import MEDICINE_LEXICON_PATH

MEDICATION_PREFIX_PATTERN = re.compile(r"^(Tab\.|Cap\.)\s+", flags=re.IGNORECASE)
DOSAGE_START_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:mg|mcg|g|gm|ml|iu|units?)\b",
    flags=re.IGNORECASE,
)
FREQUENCY_START_PATTERN = re.compile(
    r"\b(?:one|two|three|once|twice|thrice|daily|weekly|monthly|before|after|every|at)\b",
    flags=re.IGNORECASE,
)

_medicine_lexicon_cache = None


def _load_medicine_lexicon() -> dict[str, str]:
    global _medicine_lexicon_cache

    if _medicine_lexicon_cache is not None:
        return _medicine_lexicon_cache

    lexicon: dict[str, str] = {}
    if MEDICINE_LEXICON_PATH.exists():
        for line in MEDICINE_LEXICON_PATH.read_text(encoding="utf-8").splitlines():
            medicine = line.strip()
            if not medicine:
                continue
            lexicon[medicine.casefold()] = medicine

    _medicine_lexicon_cache = lexicon
    return lexicon


def _split_medication_line(candidate: str) -> tuple[str, str, str]:
    prefix_match = MEDICATION_PREFIX_PATTERN.match(candidate)
    prefix = prefix_match.group(0) if prefix_match else ""
    remainder = candidate[len(prefix):].strip()
    if not remainder:
        return prefix, "", ""

    dosage_match = DOSAGE_START_PATTERN.search(remainder)
    frequency_match = FREQUENCY_START_PATTERN.search(remainder)

    split_index = len(remainder)
    if dosage_match:
        split_index = min(split_index, dosage_match.start())
    if frequency_match:
        split_index = min(split_index, frequency_match.start())

    medicine_name = remainder[:split_index].strip(" -,:;.")
    suffix = remainder[split_index:].strip()
    return prefix, medicine_name, suffix


def _correct_medicine_name(name: str) -> str:
    lexicon = _load_medicine_lexicon()
    if not name or not lexicon:
        return name

    lowered_name = name.casefold()
    if lowered_name in lexicon:
        return lexicon[lowered_name]

    matches = get_close_matches(lowered_name, list(lexicon.keys()), n=1, cutoff=0.78)
    if not matches:
        return name

    return lexicon[matches[0]]


def correct_medication_candidate(candidate: str) -> str:
    prefix, medicine_name, suffix = _split_medication_line(candidate)
    if not medicine_name:
        return candidate

    corrected_name = _correct_medicine_name(medicine_name)
    parts = [part for part in [prefix.strip(), corrected_name, suffix] if part]
    return " ".join(parts).strip()
