"""Audit, label-map, combine (Text + Image OCR), clean, deduplicate, and cluster Marathi news.

Original Excel datasets and Media/ folders inside Data/ remain strictly READ-ONLY.
Combines:
    `title` + `article_text` + `ocr_raw_text` (extracted from `image_path` via extract_ocr.py)

Outputs written to outputs/dataset_summary/ and outputs/processed/:
- dataset_audit.json & dataset_audit_summary.csv
- label_mapping_log.csv
- excluded_rows.csv
- near_duplicate_clusters.csv
- data_cleaning_log.json
- python_environment.json
- marathi_news_cleaned.csv & marathi_news_cleaned.xlsx
"""

from __future__ import annotations

import json
import logging
import platform
import re
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CLASS_LABELS,
    CLEANED_CSV,
    CLEANED_XLSX,
    DATA_CLEANING_LOG_JSON,
    DATASET_AUDIT_CSV,
    DATASET_AUDIT_JSON,
    EXCLUDED_ROWS_CSV,
    FAKE_EXCEL_PATH,
    LABEL_FAKE,
    LABEL_MAPPING_LOG_CSV,
    LABEL_REAL,
    MIN_MARATHI_WORDS,
    NEAR_DUP_COSINE_THRESHOLD,
    NEAR_DUPLICATES_CSV,
    OCR_PER_ARTICLE_CSV,
    PYTHON_ENV_JSON,
    RAW_AUDIT_PATTERNS,
    REAL_EXCEL_PATH,
    REQUIRED_COLUMNS,
    ensure_directories,
)
from src.text_preprocessing import (
    ASCII_LETTER_RE,
    clean_marathi_text,
    detect_boilerplate_hits,
    devanagari_char_ratio,
    map_raw_label,
    sanitize_for_excel,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

RAW_AUDIT_COMPILED = [re.compile(p, flags=re.IGNORECASE | re.UNICODE) for p in RAW_AUDIT_PATTERNS]


def extract_domain(url: object) -> str:
    if url is None or (isinstance(url, float) and np.isnan(url)):
        return "unknown"
    try:
        netloc = urlparse(str(url).strip()).netloc.lower()
        return netloc or "unknown"
    except Exception:
        return "unknown"


def record_python_environment() -> None:
    """Save Python version and exact installed package versions for reproducibility."""
    pkgs = {}
    for dist in sorted(metadata.distributions(), key=lambda d: (d.metadata.get("Name") or "").lower()):
        name = dist.metadata.get("Name")
        if name:
            pkgs[name] = dist.version
    env_info = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": pkgs,
    }
    PYTHON_ENV_JSON.write_text(json.dumps(env_info, ensure_ascii=False, indent=2), encoding="utf-8")


def audit_raw_excel(df: pd.DataFrame, name: str, path: Path) -> Dict:
    """Compute transparent schema, missingness, and domain diagnostics on one raw Excel file."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"{name} missing required columns: {missing_cols}")

    raw_labels = Counter((repr(v), type(v).__name__) for v in df["label"])
    domains = df["source"].map(extract_domain).value_counts().to_dict()
    comb_raw = (df["title"].fillna("").astype(str) + " " + df["article_text"].fillna("").astype(str))
    deva_re = re.compile(r"[\u0900-\u097F]")
    lat_re = re.compile(r"[A-Za-z]")

    return {
        "dataset": name,
        "path": str(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": {c: int(df[c].isna().sum()) for c in df.columns},
        "unique_article_ids": int(df["article_id"].nunique(dropna=False)),
        "exact_dup_title_text": int(df.duplicated(subset=["title", "article_text"]).sum()),
        "rows_with_devanagari": int(comb_raw.str.contains(deva_re).sum()),
        "rows_with_latin": int(comb_raw.str.contains(lat_re).sum()),
        "source_domains": {str(k): int(v) for k, v in domains.items()},
        "raw_label_counts": [
            {"raw_label_repr": k[0], "python_type": k[1], "count": int(v)}
            for k, v in sorted(raw_labels.items(), key=lambda x: (-x[1], x[0][0]))
        ],
    }


def cluster_near_duplicates(texts: List[str], article_ids: List[str], labels: List[int], threshold: float) -> Tuple[List[str], pd.DataFrame, int]:
    """Group articles with word TF-IDF cosine similarity >= threshold via union-find."""
    n = len(texts)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"[^\s]+",
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X = vec.fit_transform([t if t else "__empty__" for t in texts])

    pair_count = 0
    block = 512
    for start in range(0, n, block):
        end = min(start + block, n)
        sim = cosine_similarity(X[start:end], X, dense_output=False)
        coo = sim.tocoo()
        for r, c, val in zip(coo.row, coo.col, coo.data):
            i = start + int(r)
            j = int(c)
            if j > i and float(val) >= threshold:
                union(i, j)
                pair_count += 1

    clusters: Dict[int, List[int]] = {}
    for idx in range(n):
        root = find(idx)
        clusters.setdefault(root, []).append(idx)

    group_ids = [""] * n
    cluster_rows = []
    multi_clusters = 0
    for cid, members in enumerate(sorted(clusters.values(), key=lambda m: m[0])):
        gid = f"GRP_{cid:05d}"
        for m in members:
            group_ids[m] = gid
        if len(members) > 1:
            multi_clusters += 1
            lbl_set = sorted({labels[m] for m in members})
            cluster_rows.append(
                {
                    "group_id": gid,
                    "cluster_size": len(members),
                    "cross_class": int(len(lbl_set) > 1),
                    "labels": ",".join(str(x) for x in lbl_set),
                    "article_ids": ";".join(article_ids[m] for m in members),
                }
            )

    clusters_df = pd.DataFrame(cluster_rows)
    return group_ids, clusters_df, pair_count


def export_excel_safe(df: pd.DataFrame, path: Path) -> None:
    """Export dataframe safely to Excel, stripping XML-illegal chars and truncating ultra-long cells."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].map(lambda x: sanitize_for_excel(x)[:32000] if isinstance(x, str) else x)
    out.to_excel(path, index=False, engine="openpyxl")


def main() -> None:
    ensure_directories()
    record_python_environment()

    if not FAKE_EXCEL_PATH.exists():
        raise FileNotFoundError(f"Fake Excel dataset not found: {FAKE_EXCEL_PATH}")
    if not REAL_EXCEL_PATH.exists():
        raise FileNotFoundError(f"Real Excel dataset not found: {REAL_EXCEL_PATH}")
    if not OCR_PER_ARTICLE_CSV.exists():
        raise FileNotFoundError(
            f"Per-article OCR file not found: {OCR_PER_ARTICLE_CSV}. Run `python src/extract_ocr.py` first."
        )

    logger.info("Reading original Excel datasets (strictly read-only)...")
    fake_raw = pd.read_excel(FAKE_EXCEL_PATH)
    real_raw = pd.read_excel(REAL_EXCEL_PATH)
    ocr_df = pd.read_csv(OCR_PER_ARTICLE_CSV, dtype={"article_id": str}, keep_default_na=False)

    fake_audit = audit_raw_excel(fake_raw, "fake_dataset", FAKE_EXCEL_PATH)
    real_audit = audit_raw_excel(real_raw, "real_dataset", REAL_EXCEL_PATH)

    fake_raw["source_dataset"] = "fake_dataset"
    real_raw["source_dataset"] = "real_dataset"
    combined = pd.concat([fake_raw, real_raw], ignore_index=True)
    combined["article_id"] = combined["article_id"].astype(str).str.strip()
    raw_combined_rows = len(combined)

    # Verify 1-to-1 merge with OCR results
    ocr_cols = [
        "article_id",
        "n_images_linked",
        "n_images_ok",
        "n_images_skipped_tiny",
        "n_images_error",
        "path_status",
        "ocr_raw_text",
        "ocr_clean_marathi",
        "ocr_clean_marathi_debiased",
        "ocr_marathi_word_count",
    ]
    combined = combined.merge(ocr_df[ocr_cols], on="article_id", how="left")
    combined["ocr_raw_text"] = combined["ocr_raw_text"].fillna("").astype(str)
    combined["ocr_clean_marathi"] = combined["ocr_clean_marathi"].fillna("").astype(str)
    combined["ocr_clean_marathi_debiased"] = combined["ocr_clean_marathi_debiased"].fillna("").astype(str)
    combined["n_images_linked"] = combined["n_images_linked"].fillna(0).astype(int)
    combined["n_images_ok"] = combined["n_images_ok"].fillna(0).astype(int)
    combined["ocr_marathi_word_count"] = combined["ocr_marathi_word_count"].fillna(0).astype(int)

    # Label mapping with full audit log
    mapped_labels = []
    map_reasons = []
    log_counter: Counter = Counter()
    for src_ds, raw_lbl in zip(combined["source_dataset"], combined["label"]):
        m, reason = map_raw_label(raw_lbl, src_ds)
        mapped_labels.append(m)
        map_reasons.append(reason)
        log_counter[(src_ds, repr(raw_lbl), type(raw_lbl).__name__, "EXCLUDE" if m is None else str(m), "exclude" if m is None else "keep", reason)] += 1

    combined["mapped_label"] = mapped_labels
    combined["label_reason"] = map_reasons

    label_log_rows = [
        {
            "source_dataset": k[0],
            "raw_label_repr": k[1],
            "raw_python_type": k[2],
            "mapped_label": k[3],
            "action": k[4],
            "reason": k[5],
            "count": v,
        }
        for k, v in sorted(log_counter.items(), key=lambda x: (x[0][0], x[0][4], -x[1]))
    ]
    pd.DataFrame(label_log_rows).to_csv(LABEL_MAPPING_LOG_CSV, index=False, encoding="utf-8-sig")

    excluded_records: List[Dict] = []
    excl_mask = combined["mapped_label"].isna()
    for _, r in combined[excl_mask].iterrows():
        excluded_records.append(
            {
                "article_id": r["article_id"],
                "source_dataset": r["source_dataset"],
                "raw_label": repr(r["label"]),
                "title": str(r["title"])[:200],
                "exclusion_stage": "label_mapping",
                "reason": r["label_reason"],
            }
        )
    df = combined[~excl_mask].copy()
    df["label"] = df["mapped_label"].astype(int)
    df["label_name"] = df["label"].map(CLASS_LABELS)
    after_label_mapping = len(df)
    excluded_label_rows = raw_combined_rows - after_label_mapping

    # Construct raw text fields (Text-only vs Image-OCR-only vs Multimodal)
    title_str = df["title"].fillna("").astype(str).str.strip()
    body_str = df["article_text"].fillna("").astype(str).str.strip()
    ocr_str = df["ocr_raw_text"].fillna("").astype(str).str.strip()

    df["source_domain"] = df["source"].map(extract_domain)
    df["text_only_raw"] = (title_str + " " + body_str).str.strip()
    df["combined_raw_text"] = (title_str + " " + body_str + " " + ocr_str).str.strip()

    logger.info("Applying strictly Marathi/Devanagari-only text cleaning...")
    df["clean_text_only_raw"] = [clean_marathi_text(t, strip_watermarks=False) for t in df["text_only_raw"]]
    df["clean_text_only_debiased"] = [clean_marathi_text(t, strip_watermarks=True) for t in df["text_only_raw"]]
    df["clean_text_raw"] = [clean_marathi_text(t, strip_watermarks=False) for t in df["combined_raw_text"]]
    df["clean_text_debiased"] = [clean_marathi_text(t, strip_watermarks=True) for t in df["combined_raw_text"]]

    df["marathi_word_count_raw"] = [len(t.split()) if t else 0 for t in df["clean_text_raw"]]
    df["marathi_word_count_debiased"] = [len(t.split()) if t else 0 for t in df["clean_text_debiased"]]
    df["text_only_word_count"] = [len(t.split()) if t else 0 for t in df["clean_text_only_raw"]]
    df["ocr_word_count"] = df["ocr_marathi_word_count"].astype(int)
    df["devanagari_ratio_before"] = [devanagari_char_ratio(t) for t in df["combined_raw_text"]]
    df["devanagari_ratio_after"] = [devanagari_char_ratio(t) for t in df["clean_text_raw"]]
    df["raw_has_english"] = df["combined_raw_text"].str.contains(ASCII_LETTER_RE).astype(int)
    df["has_valid_ocr"] = (df["ocr_word_count"] >= MIN_MARATHI_WORDS).astype(int)

    # Audit boilerplate / watermark hits inside Marathi text
    bp_hits = [detect_boilerplate_hits(t) for t in df["clean_text_raw"]]
    df["boilerplate_hit_count"] = [len(h) for h in bp_hits]
    df["boilerplate_terms_found"] = [";".join(h[:10]) for h in bp_hits]

    # Drop rows with fewer than MIN_MARATHI_WORDS meaningful Marathi words across combined text
    short_mask = df["marathi_word_count_raw"] < MIN_MARATHI_WORDS
    for _, r in df[short_mask].iterrows():
        excluded_records.append(
            {
                "article_id": r["article_id"],
                "source_dataset": r["source_dataset"],
                "raw_label": repr(r["label"]),
                "title": str(r["title"])[:200],
                "exclusion_stage": "min_marathi_words",
                "reason": f"marathi_word_count_raw={r['marathi_word_count_raw']}<{MIN_MARATHI_WORDS}",
            }
        )
    df = df[~short_mask].copy()
    after_short_filter = len(df)
    excluded_short_rows = after_label_mapping - after_short_filter

    # Exact deduplication on normalized combined Marathi text (and title+body fallback)
    df["_dedup_key"] = df["clean_text_raw"].str.strip()
    dup_mask = df.duplicated(subset=["_dedup_key"], keep="first")
    # Also catch identical (title, article_text) when OCR text differs only by watermark noise
    dup_tb_mask = df.duplicated(subset=["clean_text_only_raw"], keep="first") & (df["clean_text_only_raw"] != "")
    combined_dup = dup_mask | dup_tb_mask
    for _, r in df[combined_dup].iterrows():
        excluded_records.append(
            {
                "article_id": r["article_id"],
                "source_dataset": r["source_dataset"],
                "raw_label": repr(r["label"]),
                "title": str(r["title"])[:200],
                "exclusion_stage": "exact_deduplication",
                "reason": "duplicate_cleaned_text_or_title_body",
            }
        )
    df = df[~combined_dup].drop(columns=["_dedup_key"]).reset_index(drop=True)
    after_dedup = len(df)
    excluded_dup_rows = after_short_filter - after_dedup

    df["has_valid_text_raw"] = (df["marathi_word_count_raw"] >= MIN_MARATHI_WORDS).astype(int)
    df["has_valid_text_debiased"] = (df["marathi_word_count_debiased"] >= MIN_MARATHI_WORDS).astype(int)
    df["has_valid_text_only"] = (df["text_only_word_count"] >= MIN_MARATHI_WORDS).astype(int)

    # Zero-ASCII guarantee assertions
    ascii_raw = int(df["clean_text_raw"].str.contains(ASCII_LETTER_RE).sum())
    ascii_deb = int(df["clean_text_debiased"].str.contains(ASCII_LETTER_RE).sum())
    assert ascii_raw == 0, f"Found {ascii_raw} rows with ASCII letters in clean_text_raw!"
    assert ascii_deb == 0, f"Found {ascii_deb} rows with ASCII letters in clean_text_debiased!"

    # Near-duplicate clustering on combined Marathi text
    logger.info("Clustering near-duplicate articles (cosine >= %.2f)...", NEAR_DUP_COSINE_THRESHOLD)
    group_ids, clusters_df, pair_count = cluster_near_duplicates(
        df["clean_text_raw"].tolist(),
        df["article_id"].tolist(),
        df["label"].tolist(),
        NEAR_DUP_COSINE_THRESHOLD,
    )
    df["group_id"] = group_ids
    clusters_df.to_csv(NEAR_DUPLICATES_CSV, index=False, encoding="utf-8-sig")
    pd.DataFrame(excluded_records).to_csv(EXCLUDED_ROWS_CSV, index=False, encoding="utf-8-sig")

    # Select clean column order for processed dataset
    out_cols = [
        "article_id",
        "group_id",
        "source_dataset",
        "source_domain",
        "source",
        "label",
        "label_name",
        "label_reason",
        "title",
        "article_text",
        "article_word_count",
        "image_path",
        "n_images_linked",
        "n_images_ok",
        "n_images_skipped_tiny",
        "n_images_error",
        "path_status",
        "ocr_raw_text",
        "ocr_clean_marathi",
        "ocr_clean_marathi_debiased",
        "clean_text_only_raw",
        "clean_text_only_debiased",
        "clean_text_raw",
        "clean_text_debiased",
        "text_only_word_count",
        "ocr_word_count",
        "marathi_word_count_raw",
        "marathi_word_count_debiased",
        "devanagari_ratio_before",
        "devanagari_ratio_after",
        "raw_has_english",
        "has_valid_ocr",
        "has_valid_text_only",
        "has_valid_text_raw",
        "has_valid_text_debiased",
        "boilerplate_hit_count",
        "boilerplate_terms_found",
    ]
    out_df = df[out_cols].copy()
    out_df.to_csv(CLEANED_CSV, index=False, encoding="utf-8-sig")
    export_excel_safe(out_df, CLEANED_XLSX)

    real_df = out_df[out_df["label"] == LABEL_REAL]
    fake_df = out_df[out_df["label"] == LABEL_FAKE]

    cleaning_log = {
        "text_columns_used": ["title", "article_text", "image_path (OCR text)"],
        "raw_combined_rows": int(raw_combined_rows),
        "after_label_mapping": int(after_label_mapping),
        "excluded_label_rows": int(excluded_label_rows),
        "after_min_marathi_words_filter": int(after_short_filter),
        "excluded_short_rows": int(excluded_short_rows),
        "after_exact_deduplication": int(after_dedup),
        "excluded_exact_duplicates": int(excluded_dup_rows),
        "min_marathi_words": int(MIN_MARATHI_WORDS),
        "ascii_letters_remaining_raw": ascii_raw,
        "ascii_letters_remaining_debiased": ascii_deb,
        "near_duplicate_cosine_threshold": float(NEAR_DUP_COSINE_THRESHOLD),
        "near_duplicate_pairs": int(pair_count),
        "multi_article_clusters": int(len(clusters_df)),
        "total_groups": int(out_df["group_id"].nunique()),
        "final_real_0": int(len(real_df)),
        "final_fake_1": int(len(fake_df)),
        "real_with_valid_ocr": int(real_df["has_valid_ocr"].sum()),
        "fake_with_valid_ocr": int(fake_df["has_valid_ocr"].sum()),
        "real_with_valid_ocr_pct": round(100.0 * real_df["has_valid_ocr"].mean(), 2),
        "fake_with_valid_ocr_pct": round(100.0 * fake_df["has_valid_ocr"].mean(), 2),
        "real_median_text_words": float(real_df["text_only_word_count"].median()),
        "fake_median_text_words": float(fake_df["text_only_word_count"].median()),
        "real_median_ocr_words": float(real_df["ocr_word_count"].median()),
        "fake_median_ocr_words": float(fake_df["ocr_word_count"].median()),
        "real_median_combined_words": float(real_df["marathi_word_count_raw"].median()),
        "fake_median_combined_words": float(fake_df["marathi_word_count_raw"].median()),
        "real_boilerplate_hit_pct": round(100.0 * (real_df["boilerplate_hit_count"] > 0).mean(), 2),
        "fake_boilerplate_hit_pct": round(100.0 * (fake_df["boilerplate_hit_count"] > 0).mean(), 2),
    }
    DATA_CLEANING_LOG_JSON.write_text(json.dumps(cleaning_log, ensure_ascii=False, indent=2), encoding="utf-8")

    audit_full = {
        "raw_datasets": [fake_audit, real_audit],
        "cleaning_summary": cleaning_log,
    }
    DATASET_AUDIT_JSON.write_text(json.dumps(audit_full, ensure_ascii=False, indent=2), encoding="utf-8")

    audit_summary_rows = [
        {"Metric": "Raw Fake Excel rows", "Value": fake_audit["rows"]},
        {"Metric": "Raw Real Excel rows", "Value": real_audit["rows"]},
        {"Metric": "Raw combined rows", "Value": raw_combined_rows},
        {"Metric": "Excluded non-fake labels (True/Explainer/Insight)", "Value": excluded_label_rows},
        {"Metric": "Excluded short (<2 Marathi words)", "Value": excluded_short_rows},
        {"Metric": "Excluded exact duplicates", "Value": excluded_dup_rows},
        {"Metric": "Final cleaned articles", "Value": after_dedup},
        {"Metric": "Final Real (0)", "Value": int(len(real_df))},
        {"Metric": "Final Fake (1)", "Value": int(len(fake_df))},
        {"Metric": "Real articles with >=2 Marathi OCR words", "Value": f"{int(real_df['has_valid_ocr'].sum())} ({cleaning_log['real_with_valid_ocr_pct']}%)"},
        {"Metric": "Fake articles with >=2 Marathi OCR words", "Value": f"{int(fake_df['has_valid_ocr'].sum())} ({cleaning_log['fake_with_valid_ocr_pct']}%)"},
        {"Metric": "Near-duplicate clusters (cosine >= 0.90)", "Value": int(len(clusters_df))},
        {"Metric": "Total unique group_ids", "Value": int(out_df["group_id"].nunique())},
        {"Metric": "ASCII letters remaining (clean_text_raw)", "Value": ascii_raw},
        {"Metric": "ASCII letters remaining (clean_text_debiased)", "Value": ascii_deb},
        {"Metric": "Real Marathi boilerplate hit rate (%)", "Value": cleaning_log["real_boilerplate_hit_pct"]},
        {"Metric": "Fake Marathi boilerplate hit rate (%)", "Value": cleaning_log["fake_boilerplate_hit_pct"]},
    ]
    pd.DataFrame(audit_summary_rows).to_csv(DATASET_AUDIT_CSV, index=False, encoding="utf-8-sig")

    logger.info("Saved cleaned multimodal dataset: %d rows (%d Real, %d Fake)", after_dedup, len(real_df), len(fake_df))
    logger.info("Valid Marathi OCR (>=%d words) — Real: %d (%.1f%%) | Fake: %d (%.1f%%)",
                MIN_MARATHI_WORDS, real_df["has_valid_ocr"].sum(), cleaning_log["real_with_valid_ocr_pct"],
                fake_df["has_valid_ocr"].sum(), cleaning_log["fake_with_valid_ocr_pct"])
    logger.info("Boilerplate hit rate — Real: %.2f%% | Fake: %.2f%%",
                cleaning_log["real_boilerplate_hit_pct"], cleaning_log["fake_boilerplate_hit_pct"])
    logger.info("Near-duplicate clusters: %d (%d pairs) | ASCII remaining: 0", len(clusters_df), pair_count)


if __name__ == "__main__":
    main()
