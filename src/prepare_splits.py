"""Create leak-free, group-aware stratified 70% / 15% / 15% train/validation/test splits.

All articles belonging to the same near-duplicate `group_id` are assigned to the SAME
split so duplicates or closely related articles never cross between train, val, and test.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CLEANED_CSV,
    LABEL_FAKE,
    LABEL_REAL,
    RANDOM_STATE,
    SPLIT_LEAKAGE_AUDIT_JSON,
    SPLIT_SUMMARY_CSV,
    TEST_CSV,
    TEST_RATIO,
    TEST_XLSX,
    TRAIN_CSV,
    TRAIN_RATIO,
    TRAIN_XLSX,
    VAL_CSV,
    VAL_RATIO,
    VAL_XLSX,
    ensure_directories,
)
from src.text_preprocessing import sanitize_for_excel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def export_excel_safe(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object or str(out[col].dtype) == "string":
            out[col] = out[col].map(lambda x: sanitize_for_excel(x)[:32000] if isinstance(x, str) else x)
    out.to_excel(path, index=False, engine="openpyxl")


def stratified_group_split_three_way(
    df: pd.DataFrame,
    group_col: str,
    label_col: str,
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Deterministically assign whole groups to train/val/test preserving class proportions."""
    assert abs(sum(ratios) - 1.0) < 1e-9, f"Split ratios must sum to 1.0, got {ratios}"
    rng = np.random.default_rng(seed)

    # Summarize each group by its size and majority label
    grp_records = []
    for gid, grp in df.groupby(group_col, sort=True):
        lbl_counts = grp[label_col].value_counts()
        maj_label = int(lbl_counts.index[0])
        grp_records.append(
            {
                "group_id": gid,
                "size": int(len(grp)),
                "maj_label": maj_label,
                "n_real": int((grp[label_col] == LABEL_REAL).sum()),
                "n_fake": int((grp[label_col] == LABEL_FAKE).sum()),
                "rand": float(rng.random()),
            }
        )
    grp_df = pd.DataFrame(grp_records)

    total_real = int((df[label_col] == LABEL_REAL).sum())
    total_fake = int((df[label_col] == LABEL_FAKE).sum())
    targets = {
        "train": np.array([total_real * ratios[0], total_fake * ratios[0]]),
        "val": np.array([total_real * ratios[1], total_fake * ratios[1]]),
        "test": np.array([total_real * ratios[2], total_fake * ratios[2]]),
    }
    counts = {s: np.array([0.0, 0.0]) for s in ("train", "val", "test")}
    assignment = {}

    # Place larger groups first (with deterministic random tie-break) for tight ratio balance
    grp_df = grp_df.sort_values(["size", "rand"], ascending=[False, True])
    for _, row in grp_df.iterrows():
        vec = np.array([row["n_real"], row["n_fake"]], dtype=float)
        # Pick split with largest remaining relative deficit for this group's class mix
        best_split = None
        best_score = -1e18
        for s in ("train", "val", "test"):
            rem = (targets[s] - counts[s]) / np.maximum(targets[s], 1.0)
            score = float(np.dot(vec, rem))
            if score > best_score:
                best_score = score
                best_split = s
        assignment[row["group_id"]] = best_split
        counts[best_split] += vec

    split_series = df[group_col].map(assignment)
    train_df = df[split_series == "train"].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    val_df = df[split_series == "val"].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    test_df = df[split_series == "test"].sample(frac=1.0, random_state=seed + 2).reset_index(drop=True)
    return train_df, val_df, test_df


def main() -> None:
    ensure_directories()
    if not CLEANED_CSV.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {CLEANED_CSV}. Run `python src/prepare_data.py` first.")

    df = pd.read_csv(CLEANED_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    df["label"] = df["label"].astype(int)
    df["has_valid_ocr"] = df["has_valid_ocr"].astype(int)
    df["has_valid_text_raw"] = df["has_valid_text_raw"].astype(int)
    df["has_valid_text_debiased"] = df["has_valid_text_debiased"].astype(int)
    df["has_valid_text_only"] = df["has_valid_text_only"].astype(int)

    train_df, val_df, test_df = stratified_group_split_three_way(
        df,
        group_col="group_id",
        label_col="label",
        ratios=(TRAIN_RATIO, VAL_RATIO, TEST_RATIO),
        seed=RANDOM_STATE,
    )

    # Leakage audit across splits
    sets = {
        "train": train_df,
        "val": val_df,
        "test": test_df,
    }
    leakage = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        g_overlap = len(set(sets[a]["group_id"]) & set(sets[b]["group_id"]))
        id_overlap = len(set(sets[a]["article_id"]) & set(sets[b]["article_id"]))
        txt_overlap = len(
            set(sets[a]["clean_text_raw"].str.strip()) & set(sets[b]["clean_text_raw"].str.strip()) - {""}
        )
        tb_overlap = len(
            set(sets[a]["clean_text_only_raw"].str.strip()) & set(sets[b]["clean_text_only_raw"].str.strip()) - {""}
        )
        leakage[f"{a}_vs_{b}"] = {
            "group_id_overlap": g_overlap,
            "article_id_overlap": id_overlap,
            "exact_combined_text_overlap": txt_overlap,
            "exact_text_only_overlap": tb_overlap,
        }
        assert g_overlap == 0, f"Leakage! {a} vs {b} share {g_overlap} group_ids"
        assert id_overlap == 0, f"Leakage! {a} vs {b} share {id_overlap} article_ids"
        assert txt_overlap == 0, f"Leakage! {a} vs {b} share {txt_overlap} exact combined texts"

    # Save CSV + Excel splits
    train_df.to_csv(TRAIN_CSV, index=False, encoding="utf-8-sig")
    val_df.to_csv(VAL_CSV, index=False, encoding="utf-8-sig")
    test_df.to_csv(TEST_CSV, index=False, encoding="utf-8-sig")
    export_excel_safe(train_df, TRAIN_XLSX)
    export_excel_safe(val_df, VAL_XLSX)
    export_excel_safe(test_df, TEST_XLSX)

    summary_rows = []
    total_n = len(df)
    for name, s_df in (("Train (70%)", train_df), ("Validation (15%)", val_df), ("Test (15%)", test_df)):
        n = len(s_df)
        n_real = int((s_df["label"] == LABEL_REAL).sum())
        n_fake = int((s_df["label"] == LABEL_FAKE).sum())
        n_ocr = int(s_df["has_valid_ocr"].sum())
        summary_rows.append(
            {
                "Split": name,
                "Total": n,
                "Pct_of_Total": round(100.0 * n / total_n, 2),
                "Real_0": n_real,
                "Real_Pct": round(100.0 * n_real / n, 2),
                "Fake_1": n_fake,
                "Fake_Pct": round(100.0 * n_fake / n, 2),
                "With_Valid_OCR": n_ocr,
                "Valid_OCR_Pct": round(100.0 * n_ocr / n, 2),
                "Unique_Groups": int(s_df["group_id"].nunique()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SPLIT_SUMMARY_CSV, index=False, encoding="utf-8-sig")

    audit_payload = {
        "random_state": RANDOM_STATE,
        "target_ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "actual_counts": {k: int(len(v)) for k, v in sets.items()},
        "cross_split_overlaps": leakage,
    }
    SPLIT_LEAKAGE_AUDIT_JSON.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    logger.info("Split complete (zero leakage verified):")
    print("\n" + summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
