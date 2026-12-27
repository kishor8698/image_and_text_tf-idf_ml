"""Strictly Marathi/Devanagari-only text preprocessing and verified label mapping.

Key guarantees:
1. Applies Unicode NFC normalization and removes control characters.
2. Strips URLs, emails, @mentions, HTML tags, ASCII digits (0-9), Devanagari digits (०-९),
   dandas (।, ॥), punctuation, and ALL English/Latin characters (A-Z, a-z).
3. Keeps only meaningful Devanagari word tokens containing at least one real Devanagari
   letter (vowel/consonant/matra range U+0904-U+0939, U+0958-U+0961, U+0972-U+097F).
4. Maps raw Excel labels deterministically and transparently, handling Excel's boolean
   False parsing edge case and excluding non-fake verdicts (True, Explainer, Insight).
"""

from __future__ import annotations

import re
import unicodedata
from typing import List, Optional, Tuple

from src.config import (
    LABEL_FAKE,
    LABEL_REAL,
    MARATHI_STOPWORDS,
    MARATHI_WATERMARK_AND_BOILERPLATE_PATTERNS,
)

# ---------------------------------------------------------------------------
# Compiled Regular Expressions
# ---------------------------------------------------------------------------
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b\u200c\u200d\ufeff]")
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HANDLE_RE = re.compile(r"@\w+")

# Keep strictly Devanagari script characters excluding digits (०-९) and dandas (। ॥)
NON_DEVANAGARI_RE = re.compile(r"[^\u0900-\u0963\u0970-\u097F\s]+")
DEVANAGARI_LETTER_RE = re.compile(r"[\u0904-\u0939\u0958-\u0961\u0972-\u097F]")
DEVANAGARI_CHAR_RE = re.compile(r"[\u0900-\u0963\u0970-\u097F]")
ALPHA_OR_DEVA_RE = re.compile(r"[A-Za-z\u0900-\u0963\u0970-\u097F]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
MULTI_SPACE_RE = re.compile(r"\s+")

COMPILED_MARATHI_BOILERPLATE = [
    (pat, re.compile(pat, flags=re.UNICODE))
    for pat in MARATHI_WATERMARK_AND_BOILERPLATE_PATTERNS
]

# Non-fake fact-check verdicts discovered inside fake_news_master_dataset.xlsx
EXCLUDE_LABEL_SUBSTRINGS = (
    "true",
    "सत्य",
    "explainer",
    "insight",
)
# Careful: "असत्य" (False) and "अर्धसत्य" (Mixture/Half-truth) contain "सत्य"!
# So check explicit fake substrings BEFORE excluding "सत्य" alone.
FAKE_LABEL_EXACT_OR_SUBSTRINGS = (
    "असत्य",
    "अर्धसत्य",
    "चुकीचे",
    "संमिश्र",
    "false",
    "misleading",
    "altered",
    "mixture",
    "missing context",
    "missing-context",
    "partly false",
    "satire",
)


def sanitize_for_excel(value: object) -> object:
    """Strip illegal XML/Excel control characters so openpyxl export never fails."""
    if not isinstance(value, str):
        return value
    return CTRL_RE.sub(" ", value)


def normalize_unicode(text: str) -> str:
    """Normalize text to NFC and remove invisible/control characters."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = CTRL_RE.sub(" ", text)
    return text


def detect_boilerplate_hits(text: str) -> List[str]:
    """Return unique Marathi source/fact-check boilerplate terms present in text."""
    if not text:
        return []
    norm = normalize_unicode(text)
    hits: List[str] = []
    seen = set()
    for _, regex in COMPILED_MARATHI_BOILERPLATE:
        for m in regex.finditer(norm):
            tok = m.group(0).strip()
            if tok and tok not in seen:
                seen.add(tok)
                hits.append(tok)
    return hits


def strip_boilerplate_terms(text: str) -> str:
    """Remove known fact-check publisher names, workflow & verdict terms (Exp B)."""
    out = text
    for _, regex in COMPILED_MARATHI_BOILERPLATE:
        out = regex.sub(" ", out)
    return out


def is_meaningful_marathi_token(token: str, remove_stopwords: bool = False) -> bool:
    """Keep tokens containing at least one real Devanagari letter and zero ASCII letters."""
    if not token:
        return False
    if ASCII_LETTER_RE.search(token):
        return False
    if not DEVANAGARI_LETTER_RE.search(token):
        return False
    if remove_stopwords and token in MARATHI_STOPWORDS:
        return False
    return True


def clean_marathi_text(
    raw_text: str,
    strip_watermarks: bool = False,
    remove_stopwords: bool = False,
) -> str:
    """Extract and clean strictly Marathi/Devanagari-ONLY text.

    Removes ALL English/Latin letters, URLs, emails, @mentions, HTML tags,
    digits (ASCII 0-9 & Devanagari ०-९), dandas, punctuation, and invisible symbols.
    """
    if not raw_text or not isinstance(raw_text, str):
        return ""

    text = normalize_unicode(raw_text)
    text = HTML_TAG_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    text = HANDLE_RE.sub(" ", text)

    # Retain strictly Devanagari script characters and whitespace
    text = NON_DEVANAGARI_RE.sub(" ", text)

    if strip_watermarks:
        text = strip_boilerplate_terms(text)

    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    tokens = [
        tok
        for tok in text.split(" ")
        if is_meaningful_marathi_token(tok, remove_stopwords=remove_stopwords)
    ]
    return " ".join(tokens)


def devanagari_char_ratio(text: str) -> float:
    """Return fraction of alphabetic/Devanagari characters that are Devanagari."""
    if not text:
        return 0.0
    total = len(ALPHA_OR_DEVA_RE.findall(text))
    if total == 0:
        return 0.0
    deva = len(DEVANAGARI_CHAR_RE.findall(text))
    return round(deva / total, 4)


def map_raw_label(raw_label: object, source_dataset: str) -> Tuple[Optional[int], str]:
    """Map an inspected raw Excel label value to binary label (0=Real, 1=Fake) or None (exclude).

    Args:
        raw_label: Raw cell value from Excel (handles Python bool False parsed by Excel).
        source_dataset: Either "fake_dataset" or "real_dataset".

    Returns:
        (mapped_label_or_None, reason_string)
    """
    if source_dataset == "real_dataset":
        norm = MULTI_SPACE_RE.sub(" ", str(raw_label).strip().lower())
        if norm == "real":
            return LABEL_REAL, "verified_real_label"
        return None, f"unexpected_real_dataset_label:{repr(raw_label)}"

    # Fake dataset: Excel converts literal 'FALSE' to Python bool False
    if isinstance(raw_label, bool):
        if raw_label is False:
            return LABEL_FAKE, "excel_boolean_false_mapped_to_fake"
        return None, "excel_boolean_true_excluded_ambiguous"

    if raw_label is None or (isinstance(raw_label, float) and raw_label != raw_label):
        return None, "missing_label_excluded"

    norm = MULTI_SPACE_RE.sub(" ", normalize_unicode(str(raw_label)).strip().lower())

    # Check unambiguous True/Explainer/Insight exclusions first
    if norm in {"true", "true (सत्य)", "explainer", "insight"} or (
        "true" in norm and "false" not in norm
    ) or "explainer" in norm or "insight" in norm:
        return None, f"excluded_non_fake_verdict:{norm}"

    # Check verified fake/misleading/altered/mixture verdicts
    for accept in FAKE_LABEL_EXACT_OR_SUBSTRINGS:
        if accept in norm:
            return LABEL_FAKE, f"mapped_fake_verdict:{norm}"

    # Fallback check for standalone सत्य
    if "सत्य" in norm:
        return None, f"excluded_non_fake_verdict:{norm}"

    return None, f"unrecognized_label_excluded:{repr(raw_label)}"
