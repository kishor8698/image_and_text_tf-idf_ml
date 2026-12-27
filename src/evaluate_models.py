"""Final evaluation on the untouched test split, publication plots & research_summary.xlsx.

Never modifies models or tunes hyperparameters. Evaluates:
1. Exp_A_Multimodal_Marathi_Only (Primary: Title + Article + Image OCR)
2. Exp_B_Multimodal_Debiased (Boilerplate/verdict scrubbed ablation)
3. Modality Ablation (Text-Only vs Image-OCR-Only vs Multimodal on the exact same test split)

Positive class convention: Fake News = 1, Real News = 0 (ROC-AUC uses pos_label=1 probabilities).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    DATASET_AUDIT_CSV,
    FIGURES_DIR,
    LABEL_FAKE,
    LABEL_MAPPING_LOG_CSV,
    LABEL_REAL,
    MODELS_ABLATION_DIR,
    MODELS_DEBIASED_DIR,
    MODELS_DIR,
    OCR_SUMMARY_JSON,
    RESULTS_DIR,
    SPLIT_SUMMARY_CSV,
    TEST_CSV,
    ensure_directories,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

MODEL_ORDER = [
    ("logistic_regression", "Logistic Regression"),
    ("svm", "Support Vector Machine (SVM)"),
    ("random_forest", "Random Forest"),
    ("xgboost", "XGBoost"),
    ("decision_tree", "Decision Tree"),
]

sns.set_theme(style="whitegrid", font_scale=1.0)
PALETTE = {
    "Logistic Regression": "#1f77b4",
    "Support Vector Machine (SVM)": "#ff7f0e",
    "Random Forest": "#2ca02c",
    "XGBoost": "#d62728",
    "Decision Tree": "#9467bd",
}


def find_devanagari_font() -> str | None:
    """Locate a Devanagari-capable system font on Windows for Marathi term plots."""
    candidates = ("Nirmala UI", "Mangal", "Aparajita", "Kokila", "Noto Sans Devanagari", "Kohinoor Devanagari")
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return None


def evaluate_experiment(
    experiment_name: str,
    text_col: str,
    valid_flag_col: str,
    test_df_full: pd.DataFrame,
    models_dir: Path,
    results_prefix: str,
    fig_prefix: str,
    save_figures: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """Evaluate all five saved Pipelines on the untouched test split."""
    test_df = test_df_full[test_df_full[valid_flag_col] == 1].reset_index(drop=True)
    X_test = test_df[text_col].astype(str).values
    y_test = test_df["label"].astype(int).values
    n_test = len(y_test)
    n_real = int((y_test == LABEL_REAL).sum())
    n_fake = int((y_test == LABEL_FAKE).sum())
    logger.info("Evaluating %s on test set (N=%d: Real=%d, Fake=%d)", experiment_name, n_test, n_real, n_fake)

    metric_rows = []
    cm_rows = []
    report_blocks = [
        f"EXPERIMENT: {experiment_name}",
        f"Text Column: {text_col} | Test N = {n_test} (Real=0: {n_real}, Fake=1: {n_fake})",
        "Positive Class: Fake News (1) | ROC-AUC: binary probability for class 1",
        "=" * 80,
    ]
    roc_data = {}

    fig_grid, axes = plt.subplots(2, 3, figsize=(15.5, 9.5)) if save_figures else (None, None)
    flat_axes = axes.ravel() if save_figures else []

    for idx, (slug, display_name) in enumerate(MODEL_ORDER):
        model_path = models_dir / f"{slug}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Saved model not found: {model_path}")
        pipe = joblib.load(model_path)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec_fake = precision_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0)
        rec_fake = recall_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0)
        f1_fake = f1_score(y_test, y_pred, pos_label=LABEL_FAKE, zero_division=0)
        f1_real = f1_score(y_test, y_pred, pos_label=LABEL_REAL, zero_division=0)
        f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        cm = confusion_matrix(y_test, y_pred, labels=[LABEL_REAL, LABEL_FAKE])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        metric_rows.append(
            {
                "Experiment": experiment_name,
                "Model": display_name,
                "Model_Slug": slug,
                "Test_N": n_test,
                "Accuracy": round(float(acc), 4),
                "Precision_Fake": round(float(prec_fake), 4),
                "Recall_Fake": round(float(rec_fake), 4),
                "F1_Fake": round(float(f1_fake), 4),
                "F1_Real": round(float(f1_real), 4),
                "Macro_F1": round(float(f1_macro), 4),
                "Weighted_F1": round(float(f1_weighted), 4),
                "ROC_AUC": round(float(auc), 4),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
            }
        )
        cm_rows.append(
            {
                "Experiment": experiment_name,
                "Model": display_name,
                "TN_Real_as_Real": tn,
                "FP_Real_as_Fake": fp,
                "FN_Fake_as_Real": fn,
                "TP_Fake_as_Fake": tp,
            }
        )
        rep = classification_report(
            y_test,
            y_pred,
            labels=[LABEL_REAL, LABEL_FAKE],
            target_names=["Real News (0)", "Fake News (1)"],
            digits=4,
            zero_division=0,
        )
        report_blocks.append(f"\n--- {display_name} ---\n{rep}\nConfusion Matrix [[TN, FP], [FN, TP]]: {cm.tolist()}\nROC-AUC (pos_label=1): {auc:.4f}")

        fpr, tpr, _ = roc_curve(y_test, y_prob, pos_label=LABEL_FAKE)
        roc_data[display_name] = (fpr, tpr, float(auc))

        if save_figures:
            # Individual confusion matrix
            fig_ind, ax_ind = plt.subplots(figsize=(5.4, 4.6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Real (0)", "Fake (1)"],
                yticklabels=["Real (0)", "Fake (1)"],
                annot_kws={"size": 13, "weight": "bold"},
                ax=ax_ind,
            )
            ax_ind.set_xlabel("Predicted Label", fontweight="bold")
            ax_ind.set_ylabel("True Label", fontweight="bold")
            ax_ind.set_title(f"{display_name}\n({experiment_name} | N={n_test}, Acc={acc:.4f}, F1={f1_macro:.4f})", fontsize=10, fontweight="bold")
            fig_ind.tight_layout()
            fig_ind.savefig(FIGURES_DIR / f"{fig_prefix}confusion_matrix_{slug}.png", dpi=300)
            plt.close(fig_ind)

            # Grid subplot
            ax_g = flat_axes[idx]
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                cbar=False,
                xticklabels=["Real (0)", "Fake (1)"],
                yticklabels=["Real (0)", "Fake (1)"],
                annot_kws={"size": 11, "weight": "bold"},
                ax=ax_g,
            )
            ax_g.set_title(f"{display_name}\nAcc={acc:.4f} | Macro-F1={f1_macro:.4f} | AUC={auc:.4f}", fontsize=9.5, fontweight="bold")
            ax_g.set_xlabel("Predicted")
            ax_g.set_ylabel("True")

    if save_figures:
        flat_axes[-1].axis("off")
        fig_grid.suptitle(f"Confusion Matrices — {experiment_name} (Test N={n_test})", fontsize=13, fontweight="bold", y=0.98)
        fig_grid.tight_layout(rect=[0, 0, 1, 0.95])
        fig_grid.savefig(FIGURES_DIR / f"{fig_prefix}all_confusion_matrices.png", dpi=300)
        plt.close(fig_grid)

        # ROC curves
        fig_roc, ax_roc = plt.subplots(figsize=(7.6, 5.8))
        for display_name, (fpr, tpr, auc_val) in roc_data.items():
            ax_roc.plot(fpr, tpr, lw=2.2, color=PALETTE.get(display_name), label=f"{display_name} (AUC = {auc_val:.4f})")
        ax_roc.plot([0, 1], [0, 1], "k--", lw=1.2, alpha=0.6, label="Random Chance (0.5000)")
        ax_roc.set_xlabel("False Positive Rate (Real misclassified as Fake)", fontweight="bold")
        ax_roc.set_ylabel("True Positive Rate (Fake Recall)", fontweight="bold")
        ax_roc.set_title(f"ROC Curves — {experiment_name} (pos_label = Fake [1], N={n_test})", fontweight="bold")
        ax_roc.legend(loc="lower right", frameon=True, fontsize=9)
        ax_roc.set_xlim(-0.01, 1.01)
        ax_roc.set_ylim(-0.01, 1.01)
        fig_roc.tight_layout()
        fig_roc.savefig(FIGURES_DIR / f"{fig_prefix}roc_curves.png", dpi=300)
        plt.close(fig_roc)

    res_df = pd.DataFrame(metric_rows).sort_values(["Macro_F1", "ROC_AUC"], ascending=False).reset_index(drop=True)
    cm_df = pd.DataFrame(cm_rows)

    res_df.to_csv(RESULTS_DIR / f"{results_prefix}test_results.csv", index=False, encoding="utf-8-sig")
    cm_df.to_csv(RESULTS_DIR / f"{results_prefix}confusion_matrices.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / f"{results_prefix}classification_reports.txt").write_text("\n".join(report_blocks), encoding="utf-8")

    if save_figures:
        # Grouped metric comparison bars
        metrics_to_plot = ["Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "Macro_F1", "ROC_AUC"]
        melt_df = res_df.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")
        fig_b, ax_b = plt.subplots(figsize=(11.5, 5.8))
        sns.barplot(data=melt_df, x="Metric", y="Score", hue="Model", palette=PALETTE, ax=ax_b)
        min_val = max(0.0, float(melt_df["Score"].min()) - 0.05)
        ax_b.set_ylim(min(min_val, 0.85), 1.015)
        ax_b.set_title(f"Model Performance Comparison — {experiment_name} (Test N={n_test})", fontweight="bold")
        ax_b.set_ylabel("Score", fontweight="bold")
        ax_b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.24), ncol=3, frameon=True, fontsize=9)
        fig_b.tight_layout()
        fig_b.savefig(FIGURES_DIR / f"{fig_prefix}model_comparison_bars.png", dpi=300, bbox_inches="tight")
        plt.close(fig_b)

    return res_df, cm_df, roc_data


def plot_dataset_distribution(split_df: pd.DataFrame) -> None:
    """Plot stacked Real vs Fake counts and valid OCR coverage across Train/Val/Test."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(split_df))
    real_vals = split_df["Real_0"].values
    fake_vals = split_df["Fake_1"].values

    axes[0].bar(x, real_vals, width=0.58, label="Real News (0)", color="#2e86ab")
    axes[0].bar(x, fake_vals, bottom=real_vals, width=0.58, label="Fake News (1)", color="#e05a47")
    for i, (r, f) in enumerate(zip(real_vals, fake_vals)):
        axes[0].text(i, r / 2, f"{r}\n({100*r/(r+f):.1f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        axes[0].text(i, r + f / 2, f"{f}\n({100*f/(r+f):.1f}%)", ha="center", va="center", color="white", fontweight="bold", fontsize=9)
        axes[0].text(i, r + f + 80, f"N={r+f}", ha="center", va="bottom", fontweight="bold", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(split_df["Split"])
    axes[0].set_ylim(0, float((real_vals + fake_vals).max()) * 1.14)
    axes[0].set_ylabel("Number of Articles", fontweight="bold")
    axes[0].set_title("Stratified Group-Aware Splits (Real vs Fake)", fontweight="bold")
    axes[0].legend(frameon=True)

    # OCR coverage per split
    ocr_pct = split_df["Valid_OCR_Pct"].values
    axes[1].bar(x, ocr_pct, width=0.52, color="#4ea8de")
    for i, p in enumerate(ocr_pct):
        axes[1].text(i, p + 1.5, f"{p:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(split_df["Split"])
    axes[1].set_ylim(0, 105)
    axes[1].set_ylabel("% Articles with >= 2 Marathi OCR Words", fontweight="bold")
    axes[1].set_title("Image OCR Text Availability Across Splits", fontweight="bold")

    fig.suptitle("Multimodal Marathi Fake News Dataset Distribution", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES_DIR / "dataset_distribution.png", dpi=300)
    plt.close(fig)


def plot_ablation_raw_vs_debiased(exp_a: pd.DataFrame, exp_b: pd.DataFrame) -> pd.DataFrame:
    """Compare Exp A (raw Marathi multimodal) vs Exp B (boilerplate scrubbed)."""
    merged = exp_a[["Model", "Accuracy", "F1_Fake", "Macro_F1", "ROC_AUC"]].merge(
        exp_b[["Model", "Accuracy", "F1_Fake", "Macro_F1", "ROC_AUC"]],
        on="Model",
        suffixes=("_ExpA", "_ExpB"),
    )
    merged["Delta_Macro_F1"] = (merged["Macro_F1_ExpB"] - merged["Macro_F1_ExpA"]).round(4)
    merged["Delta_Accuracy"] = (merged["Accuracy_ExpB"] - merged["Accuracy_ExpA"]).round(4)
    merged.to_csv(RESULTS_DIR / "boilerplate_ablation_results.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    x = np.arange(len(merged))
    w = 0.36
    b1 = ax.bar(x - w / 2, merged["Macro_F1_ExpA"], width=w, label="Exp A: Multimodal Marathi-Only", color="#1f77b4")
    b2 = ax.bar(x + w / 2, merged["Macro_F1_ExpB"], width=w, label="Exp B: Boilerplate/Verdict Scrubbed", color="#ff7f0e")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.4f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(merged["Model"], rotation=12, ha="right")
    ax.set_ylim(max(0.80, float(min(merged["Macro_F1_ExpA"].min(), merged["Macro_F1_ExpB"].min())) - 0.04), 1.015)
    ax.set_ylabel("Macro-F1 Score (Test Set)", fontweight="bold")
    ax.set_title("Ablation: Multimodal Raw vs Boilerplate/Verdict Scrubbed (Macro-F1)", fontweight="bold")
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "ablation_raw_vs_debiased.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return merged


def plot_modality_ablation(exp_a: pd.DataFrame, text_only: pd.DataFrame, ocr_only: pd.DataFrame) -> pd.DataFrame:
    """Compare Image-OCR-Only vs Text-Only vs Multimodal (Text + OCR) on the exact same test split."""
    comb = pd.concat(
        [
            exp_a.assign(Modality="Multimodal (Text + OCR)"),
            text_only.assign(Modality="Text-Only (Title + Body)"),
            ocr_only.assign(Modality="Image-OCR-Only"),
        ],
        ignore_index=True,
    )
    comb.to_csv(RESULTS_DIR / "modality_ablation_results.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    mod_palette = {
        "Image-OCR-Only": "#f4a261",
        "Text-Only (Title + Body)": "#2a9d8f",
        "Multimodal (Text + OCR)": "#264653",
    }
    order = [m for _, m in MODEL_ORDER]
    sns.barplot(data=comb, x="Model", y="Macro_F1", hue="Modality", order=order,
                hue_order=["Image-OCR-Only", "Text-Only (Title + Body)", "Multimodal (Text + OCR)"],
                palette=mod_palette, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    ax.set_ylim(max(0.70, float(comb["Macro_F1"].min()) - 0.06), 1.03)
    ax.set_ylabel("Macro-F1 Score (Test Set)", fontweight="bold")
    ax.set_xlabel("")
    ax.set_title("Modality Ablation: Image-OCR-Only vs Text-Only vs Multimodal (Text + OCR)", fontweight="bold")
    ax.tick_params(axis="x", rotation=10)
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "modality_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return comb


def plot_top_tfidf_terms(csv_path: Path, out_path: Path, title_suffix: str) -> None:
    """Plot top Devanagari TF-IDF terms for Fake (1) vs Real (0) using Logistic Regression."""
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path)
    lr = df[df["Model"] == "Logistic Regression"].copy()
    if lr.empty:
        return
    fake_top = lr[lr["Class"] == "Fake (1)"].sort_values("Weight", ascending=True).tail(15)
    real_top = lr[lr["Class"] == "Real (0)"].sort_values("Weight", ascending=False).tail(15)

    dev_font = find_devanagari_font()
    if dev_font:
        plt.rcParams["font.family"] = dev_font

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 6.5))
    axes[0].barh(real_top["Term"], real_top["Weight"].abs(), color="#2e86ab")
    axes[0].set_title("Top Real News (0) Terms | |Weight|", fontweight="bold")
    axes[0].set_xlabel("Absolute LR Coefficient")

    axes[1].barh(fake_top["Term"], fake_top["Weight"].abs(), color="#e05a47")
    axes[1].set_title("Top Fake News (1) Terms | |Weight|", fontweight="bold")
    axes[1].set_xlabel("Absolute LR Coefficient")

    fig.suptitle(f"Top Discriminative Marathi TF-IDF Terms — {title_suffix}", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    plt.rcParams["font.family"] = "sans-serif"


def export_research_summary_excel(
    exp_a: pd.DataFrame,
    cm_a: pd.DataFrame,
    exp_b: pd.DataFrame,
    cm_b: pd.DataFrame,
    bp_ablation: pd.DataFrame,
    mod_ablation: pd.DataFrame,
    split_df: pd.DataFrame,
) -> None:
    """Create a polished multi-sheet executive workbook for the Ph.D. research guide."""
    out_xlsx = RESULTS_DIR / "research_summary.xlsx"
    best_a = exp_a.iloc[0]
    best_b = exp_b.iloc[0]
    ocr_info = json.loads(OCR_SUMMARY_JSON.read_text(encoding="utf-8")) if OCR_SUMMARY_JSON.exists() else {}

    overview_rows = [
        {"Item": "Project Title", "Details": "Marathi Fake News Detection (Multimodal: Text + Image OCR) Using Traditional ML"},
        {"Item": "Class Label Convention", "Details": "0 = Real News (Negative) | 1 = Fake News (Positive, pos_label=1)"},
        {"Item": "Modality Inputs", "Details": "title + article_text + Tesseract OCR text extracted from Excel image_path"},
        {"Item": "Language Filter", "Details": "Strictly Marathi/Devanagari-only (0 English/ASCII letters in TF-IDF vocab)"},
        {"Item": "Feature Extraction", "Details": "Devanagari-safe TF-IDF fitted strictly inside Pipeline on train split/folds"},
        {"Item": "Splitting Strategy", "Details": "Group-aware Stratified 70% Train / 15% Val / 15% Test (zero leakage audited)"},
        {"Item": "Best Exp A Model (Multimodal)", "Details": f"{best_a['Model']} (Acc={best_a['Accuracy']:.4f}, Macro-F1={best_a['Macro_F1']:.4f}, AUC={best_a['ROC_AUC']:.4f})"},
        {"Item": "Best Exp B Model (Debiased)", "Details": f"{best_b['Model']} (Acc={best_b['Accuracy']:.4f}, Macro-F1={best_b['Macro_F1']:.4f}, AUC={best_b['ROC_AUC']:.4f})"},
        {"Item": "Total Linked Images OCR'd", "Details": str(ocr_info.get("total_linked_images", "N/A"))},
        {"Item": "Fake Articles w/ Marathi OCR", "Details": str(ocr_info.get("fake_articles_with_marathi_ocr", "N/A"))},
        {"Item": "Real Articles w/ Marathi OCR", "Details": str(ocr_info.get("real_articles_with_marathi_ocr", "N/A"))},
    ]

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        pd.DataFrame(overview_rows).to_excel(writer, sheet_name="Overview", index=False)
        if DATASET_AUDIT_CSV.exists():
            pd.read_csv(DATASET_AUDIT_CSV).to_excel(writer, sheet_name="Dataset_Audit", index=False)
        if LABEL_MAPPING_LOG_CSV.exists():
            pd.read_csv(LABEL_MAPPING_LOG_CSV).to_excel(writer, sheet_name="Label_Mapping_Log", index=False)
        split_df.to_excel(writer, sheet_name="Split_Summary", index=False)
        if (RESULTS_DIR / "validation_results.csv").exists():
            pd.read_csv(RESULTS_DIR / "validation_results.csv").to_excel(writer, sheet_name="ExpA_CV_Validation", index=False)
        exp_a.to_excel(writer, sheet_name="ExpA_Test_Results", index=False)
        cm_a.to_excel(writer, sheet_name="ExpA_Confusion_Matrices", index=False)
        if (RESULTS_DIR / "debiased_validation_results.csv").exists():
            pd.read_csv(RESULTS_DIR / "debiased_validation_results.csv").to_excel(writer, sheet_name="ExpB_CV_Validation", index=False)
        exp_b.to_excel(writer, sheet_name="ExpB_Test_Results", index=False)
        cm_b.to_excel(writer, sheet_name="ExpB_Confusion_Matrices", index=False)
        bp_ablation.to_excel(writer, sheet_name="Boilerplate_Ablation", index=False)
        mod_ablation.to_excel(writer, sheet_name="Modality_Ablation", index=False)
        if (RESULTS_DIR / "top_tfidf_features.csv").exists():
            pd.read_csv(RESULTS_DIR / "top_tfidf_features.csv").to_excel(writer, sheet_name="ExpA_Top_TFIDF", index=False)
        if (RESULTS_DIR / "debiased_top_tfidf_features.csv").exists():
            pd.read_csv(RESULTS_DIR / "debiased_top_tfidf_features.csv").to_excel(writer, sheet_name="ExpB_Top_TFIDF", index=False)
    logger.info("Saved executive summary workbook -> %s", out_xlsx)


def main() -> None:
    ensure_directories()
    if not TEST_CSV.exists():
        raise FileNotFoundError(f"Test split not found: {TEST_CSV}")

    test_df = pd.read_csv(TEST_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    test_df["label"] = test_df["label"].astype(int)
    test_df["has_valid_text_raw"] = test_df["has_valid_text_raw"].astype(int)
    test_df["has_valid_text_debiased"] = test_df["has_valid_text_debiased"].astype(int)
    test_df["has_valid_text_only"] = test_df["has_valid_text_only"].astype(int)
    test_df["has_valid_ocr"] = test_df["has_valid_ocr"].astype(int)

    split_df = pd.read_csv(SPLIT_SUMMARY_CSV)
    plot_dataset_distribution(split_df)

    # Experiment A (Primary: Multimodal Marathi-Only)
    exp_a, cm_a, _ = evaluate_experiment(
        experiment_name="Exp_A_Multimodal_Marathi_Only",
        text_col="clean_text_raw",
        valid_flag_col="has_valid_text_raw",
        test_df_full=test_df,
        models_dir=MODELS_DIR,
        results_prefix="",
        fig_prefix="",
        save_figures=True,
    )

    # Experiment B (Ablation: Multimodal Debiased)
    exp_b, cm_b, _ = evaluate_experiment(
        experiment_name="Exp_B_Multimodal_Debiased",
        text_col="clean_text_debiased",
        valid_flag_col="has_valid_text_debiased",
        test_df_full=test_df,
        models_dir=MODELS_DEBIASED_DIR,
        results_prefix="debiased_",
        fig_prefix="debiased_",
        save_figures=True,
    )

    # Modality Ablation (same test split, no duplicate individual CMs needed)
    text_only_res, _, _ = evaluate_experiment(
        experiment_name="Modality_Text_Only",
        text_col="clean_text_only_raw",
        valid_flag_col="has_valid_text_only",
        test_df_full=test_df,
        models_dir=MODELS_ABLATION_DIR / "text_only",
        results_prefix="text_only_",
        fig_prefix="text_only_",
        save_figures=False,
    )
    ocr_only_res, _, _ = evaluate_experiment(
        experiment_name="Modality_Image_OCR_Only",
        text_col="ocr_clean_marathi",
        valid_flag_col="has_valid_ocr",
        test_df_full=test_df,
        models_dir=MODELS_ABLATION_DIR / "ocr_only",
        results_prefix="ocr_only_",
        fig_prefix="ocr_only_",
        save_figures=False,
    )

    bp_ablation = plot_ablation_raw_vs_debiased(exp_a, exp_b)
    mod_ablation = plot_modality_ablation(exp_a, text_only_res, ocr_only_res)
    plot_top_tfidf_terms(RESULTS_DIR / "top_tfidf_features.csv", FIGURES_DIR / "top_tfidf_terms.png", "Exp A (Multimodal)")
    plot_top_tfidf_terms(RESULTS_DIR / "debiased_top_tfidf_features.csv", FIGURES_DIR / "debiased_top_tfidf_terms.png", "Exp B (Debiased)")

    export_research_summary_excel(exp_a, cm_a, exp_b, cm_b, bp_ablation, mod_ablation, split_df)

    print("\n" + "=" * 92)
    print("FINAL TEST RESULTS — EXPERIMENT A (Multimodal: Title + Article + Image OCR)")
    print("=" * 92)
    print(exp_a[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "Macro_F1", "ROC_AUC", "TN", "FP", "FN", "TP"]].to_string(index=False))

    print("\n" + "=" * 92)
    print("FINAL TEST RESULTS — EXPERIMENT B (Multimodal Debiased: Boilerplate Scrubbed)")
    print("=" * 92)
    print(exp_b[["Model", "Accuracy", "Precision_Fake", "Recall_Fake", "F1_Fake", "Macro_F1", "ROC_AUC", "TN", "FP", "FN", "TP"]].to_string(index=False))

    print("\n" + "=" * 92)
    print("MODALITY ABLATION (TEST) — IMAGE-OCR-ONLY vs TEXT-ONLY vs MULTIMODAL")
    print("=" * 92)
    print(mod_ablation[["Modality", "Model", "Test_N", "Accuracy", "F1_Fake", "Macro_F1", "ROC_AUC"]].to_string(index=False))


if __name__ == "__main__":
    main()
