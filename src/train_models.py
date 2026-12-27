"""Leak-free TF-IDF Pipeline training & hyperparameter tuning on Train/Val ONLY.

Strictly prevents data leakage:
- Every model wraps a Devanagari-safe TfidfVectorizer inside a scikit-learn Pipeline.
- Hyperparameters are selected via 5-fold StratifiedGroupKFold strictly on train.csv.
- Validation set (val.csv) is used ONLY for reporting validation performance & verification.
- Test set (test.csv) is NEVER loaded or touched in this script.
- Asserts 0 ASCII/English letters exist in every fitted TF-IDF vocabulary.

Experiments executed:
1. Exp_A_Multimodal_Marathi_Only (Primary): title + article_text + image_ocr
2. Exp_B_Multimodal_Debiased (Ablation): same combined text with boilerplate/verdict scrubbed
3. Modality Ablation (same split, default tuned config family):
   - Text_Only (title + article_text)
   - Image_OCR_Only (image_ocr only, evaluated on articles with >=2 Marathi OCR words)
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CV_FOLDS,
    LABEL_FAKE,
    MODELS_ABLATION_DIR,
    MODELS_DEBIASED_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    RESULTS_DIR,
    TFIDF_CONFIG,
    TRAIN_CSV,
    VAL_CSV,
    VECTORIZERS_DIR,
    ensure_directories,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

ASCII_RE = re.compile(r"[A-Za-z]")


def make_tfidf(ngram_range: Tuple[int, int], max_features: int, min_df: int = 2) -> TfidfVectorizer:
    """Create a Devanagari-safe word TF-IDF vectorizer."""
    return TfidfVectorizer(
        analyzer=TFIDF_CONFIG["analyzer"],
        token_pattern=TFIDF_CONFIG["token_pattern"],
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        max_df=TFIDF_CONFIG["max_df"],
        sublinear_tf=TFIDF_CONFIG["sublinear_tf"],
        lowercase=False,
        dtype=np.float32,
    )


def assert_no_english_in_vocab(vec: TfidfVectorizer, context: str) -> None:
    """Verify strictly Marathi/Devanagari-only TF-IDF vocabulary."""
    bad = [tok for tok in vec.get_feature_names_out() if ASCII_RE.search(tok)]
    if bad:
        raise AssertionError(f"[{context}] Found {len(bad)} English/ASCII tokens in TF-IDF vocab: {bad[:10]}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """Compute binary metrics with Fake News (1) as positive class."""
    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Precision_Fake": round(float(precision_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "Recall_Fake": round(float(recall_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Fake": round(float(f1_score(y_true, y_pred, pos_label=LABEL_FAKE, zero_division=0)), 4),
        "F1_Macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def build_model_specs() -> List[Tuple[str, str, callable, List[Dict]]]:
    """Return all five model constructors and compact, well-chosen tuning grids."""
    return [
        (
            "logistic_regression",
            "Logistic Regression",
            lambda p: LogisticRegression(
                C=p["C"],
                class_weight=p["class_weight"],
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            [
                {"variant": "word_12", "C": 1.0, "class_weight": "balanced"},
                {"variant": "word_12", "C": 3.0, "class_weight": "balanced"},
                {"variant": "word_12", "C": 10.0, "class_weight": None},
                {"variant": "word_13", "C": 3.0, "class_weight": "balanced"},
            ],
        ),
        (
            "svm",
            "Support Vector Machine (SVM)",
            lambda p: CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=p["C"],
                    class_weight=p["class_weight"],
                    max_iter=3000,
                    random_state=RANDOM_STATE,
                ),
                cv=3,
                method="sigmoid",
            ),
            [
                {"variant": "word_12", "C": 0.5, "class_weight": "balanced"},
                {"variant": "word_12", "C": 1.0, "class_weight": "balanced"},
                {"variant": "word_12", "C": 2.0, "class_weight": None},
                {"variant": "word_13", "C": 1.0, "class_weight": "balanced"},
            ],
        ),
        (
            "random_forest",
            "Random Forest",
            lambda p: RandomForestClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            [
                {"variant": "tree_12", "n_estimators": 250, "max_depth": 25, "min_samples_leaf": 2},
                {"variant": "tree_12", "n_estimators": 300, "max_depth": None, "min_samples_leaf": 1},
                {"variant": "tree_12", "n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
            ],
        ),
        (
            "decision_tree",
            "Decision Tree",
            lambda p: DecisionTreeClassifier(
                criterion=p["criterion"],
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                class_weight="balanced",
                random_state=RANDOM_STATE,
            ),
            [
                {"variant": "tree_12", "criterion": "gini", "max_depth": 20, "min_samples_leaf": 2},
                {"variant": "tree_12", "criterion": "gini", "max_depth": 40, "min_samples_leaf": 2},
                {"variant": "tree_12", "criterion": "entropy", "max_depth": 30, "min_samples_leaf": 2},
            ],
        ),
        (
            "xgboost",
            "XGBoost",
            lambda p: XGBClassifier(
                n_estimators=p["n_estimators"],
                max_depth=p["max_depth"],
                learning_rate=p["learning_rate"],
                subsample=0.80,
                colsample_bytree=0.15,
                max_bin=64,
                scale_pos_weight=p["scale_pos_weight"],
                tree_method="hist",
                eval_metric="logloss",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            [
                {"variant": "tree_12", "n_estimators": 120, "max_depth": 4, "learning_rate": 0.15},
                {"variant": "tree_12", "n_estimators": 160, "max_depth": 6, "learning_rate": 0.10},
            ],
        ),
    ]


def extract_top_tfidf_terms(lr_pipe: Pipeline, svm_pipe: Pipeline, top_k: int = 25) -> pd.DataFrame:
    """Extract top positive (Fake=1) and negative (Real=0) Marathi TF-IDF terms from LR & SVM."""
    rows = []
    # Logistic Regression coefficients
    lr_vec: TfidfVectorizer = lr_pipe.named_steps["tfidf"]
    lr_clf: LogisticRegression = lr_pipe.named_steps["clf"]
    lr_names = lr_vec.get_feature_names_out()
    lr_coef = lr_clf.coef_[0]
    for idx in np.argsort(lr_coef)[-top_k:][::-1]:
        rows.append({"Model": "Logistic Regression", "Class": "Fake (1)", "Term": lr_names[idx], "Weight": round(float(lr_coef[idx]), 4)})
    for idx in np.argsort(lr_coef)[:top_k]:
        rows.append({"Model": "Logistic Regression", "Class": "Real (0)", "Term": lr_names[idx], "Weight": round(float(lr_coef[idx]), 4)})

    # Averaged calibrated LinearSVC coefficients
    svm_vec: TfidfVectorizer = svm_pipe.named_steps["tfidf"]
    svm_cal: CalibratedClassifierCV = svm_pipe.named_steps["clf"]
    svm_names = svm_vec.get_feature_names_out()
    fold_coefs = [cc.estimator.coef_[0] for cc in svm_cal.calibrated_classifiers_]
    svm_coef = np.mean(fold_coefs, axis=0)
    for idx in np.argsort(svm_coef)[-top_k:][::-1]:
        rows.append({"Model": "SVM", "Class": "Fake (1)", "Term": svm_names[idx], "Weight": round(float(svm_coef[idx]), 4)})
    for idx in np.argsort(svm_coef)[:top_k]:
        rows.append({"Model": "SVM", "Class": "Real (0)", "Term": svm_names[idx], "Weight": round(float(svm_coef[idx]), 4)})

    return pd.DataFrame(rows)


def run_experiment(
    experiment_name: str,
    text_col: str,
    valid_flag_col: str,
    train_df_full: pd.DataFrame,
    val_df_full: pd.DataFrame,
    out_models_dir: Path,
    vectorizer_out_path: Path,
    results_prefix: str,
    quick_mode: bool = False,
) -> Tuple[pd.DataFrame, Dict]:
    """Run leak-free TF-IDF + 5-model training/CV/validation for one text column."""
    logger.info("=" * 72)
    logger.info("STARTING EXPERIMENT: %s (col=%s)", experiment_name, text_col)
    logger.info("=" * 72)

    train_df = train_df_full[train_df_full[valid_flag_col] == 1].reset_index(drop=True)
    val_df = val_df_full[val_df_full[valid_flag_col] == 1].reset_index(drop=True)
    X_train = train_df[text_col].astype(str).values
    y_train = train_df["label"].astype(int).values
    groups_train = train_df["group_id"].astype(str).values

    X_val = val_df[text_col].astype(str).values
    y_val = val_df["label"].astype(int).values

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    spw = round(neg_count / max(1, pos_count), 4)
    logger.info("Train N=%d (Real=%d, Fake=%d, spw=%.3f) | Val N=%d", len(y_train), neg_count, pos_count, spw, len(y_val))

    variant_specs = {
        "word_12": ((1, 2), TFIDF_CONFIG["max_features"]),
        "word_13": ((1, 3), TFIDF_CONFIG["max_features"]),
        "tree_12": ((1, 2), TFIDF_CONFIG["tree_max_features"]),
    }

    # Save primary training-only fitted TF-IDF vectorizer for reproducibility/inspection
    primary_vec = make_tfidf(*variant_specs["word_12"])
    primary_vec.fit(X_train)
    assert_no_english_in_vocab(primary_vec, f"{experiment_name}:primary_vec")
    vectorizer_out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(primary_vec, vectorizer_out_path)
    logger.info("Saved training-only TF-IDF vectorizer (%d terms) -> %s", len(primary_vec.vocabulary_), vectorizer_out_path)

    # Pre-split CV folds & precompute TF-IDF matrices strictly PER FOLD to speed up tuning
    n_splits = 3 if quick_mode else CV_FOLDS
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds = list(sgkf.split(X_train, y_train, groups_train))
    fold_cache: Dict[str, List[Tuple]] = {}
    needed_variants = ("word_12", "tree_12") if quick_mode else ("word_12", "word_13", "tree_12")
    for var_name in needed_variants:
        ng, mf = variant_specs[var_name]
        v_list = []
        for tr_idx, va_idx in folds:
            vec = make_tfidf(ng, mf)
            X_tr = vec.fit_transform(X_train[tr_idx])
            assert_no_english_in_vocab(vec, f"{experiment_name}:{var_name}")
            X_va = vec.transform(X_train[va_idx])
            v_list.append((X_tr, y_train[tr_idx], X_va, y_train[va_idx]))
        fold_cache[var_name] = v_list

    val_rows = []
    fitted_pipelines: Dict[str, Pipeline] = {}
    cv_summary = {
        "experiment": experiment_name,
        "text_column": text_col,
        "train_n": int(len(y_train)),
        "val_n": int(len(y_val)),
        "cv_folds": n_splits,
        "primary_tfidf_vocab_size": int(len(primary_vec.vocabulary_)),
        "models": {},
    }

    for slug, display_name, builder, grid in build_model_specs():
        t_start = time.perf_counter()
        if quick_mode:
            grid = [grid[0]]
        best_mean = -1.0
        best_std = 0.0
        best_params = None

        if slug == "xgboost":
            logger.info("  [%s] Tuning %d config(s) across %d folds...", display_name, len(grid), n_splits)
        for g_idx, params in enumerate(grid, 1):
            p = dict(params)
            if slug == "xgboost":
                p["scale_pos_weight"] = spw
            var_name = p["variant"]
            scores = []
            for X_tr, y_tr, X_va, y_va in fold_cache[var_name]:
                clf = builder(p)
                clf.fit(X_tr, y_tr)
                pred = clf.predict(X_va)
                scores.append(f1_score(y_va, pred, average="macro", zero_division=0))
            mean_s = float(np.mean(scores))
            std_s = float(np.std(scores))
            if slug == "xgboost":
                logger.info("    XGB config %d/%d %s -> CV F1-Macro=%.4f ± %.4f", g_idx, len(grid), p, mean_s, std_s)
            if mean_s > best_mean:
                best_mean = mean_s
                best_std = std_s
                best_params = p

        assert best_params is not None
        best_var = best_params["variant"]
        ng, mf = variant_specs[best_var]
        best_pipe = Pipeline(
            [
                ("tfidf", make_tfidf(ng, mf)),
                ("clf", builder(best_params)),
            ]
        )
        best_pipe.fit(X_train, y_train)
        assert_no_english_in_vocab(best_pipe.named_steps["tfidf"], f"{experiment_name}:{slug}:final")
        vocab_size = int(len(best_pipe.named_steps["tfidf"].vocabulary_))
        elapsed = time.perf_counter() - t_start

        y_val_pred = best_pipe.predict(X_val)
        y_val_prob = best_pipe.predict_proba(X_val)[:, 1]
        val_metrics = compute_metrics(y_val, y_val_pred, y_val_prob)

        out_models_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_pipe, out_models_dir / f"{slug}.joblib")
        fitted_pipelines[slug] = best_pipe

        recorded_params = {
            "tfidf_variant": best_var,
            "tfidf_ngram_range": list(ng),
            "tfidf_max_features": mf,
            **{k: v for k, v in best_params.items() if k != "variant"},
        }
        row = {
            "Experiment": experiment_name,
            "Model": display_name,
            "Model_Slug": slug,
            "CV_Mean_F1_Macro": round(best_mean, 4),
            "CV_Std_F1_Macro": round(best_std, 4),
            "Val_Accuracy": val_metrics["Accuracy"],
            "Val_Precision_Fake": val_metrics["Precision_Fake"],
            "Val_Recall_Fake": val_metrics["Recall_Fake"],
            "Val_F1_Fake": val_metrics["F1_Fake"],
            "Val_F1_Macro": val_metrics["F1_Macro"],
            "Val_ROC_AUC": val_metrics["ROC_AUC"],
            "TFIDF_Vocab_Size": vocab_size,
            "Train_Time_Sec": round(elapsed, 2),
            "Best_Params": json.dumps(recorded_params),
        }
        val_rows.append(row)
        cv_summary["models"][slug] = {
            "display_name": display_name,
            "best_params": recorded_params,
            "cv_mean_f1_macro": row["CV_Mean_F1_Macro"],
            "cv_std_f1_macro": row["CV_Std_F1_Macro"],
            "tfidf_vocab_size": vocab_size,
            "train_time_sec": row["Train_Time_Sec"],
            "val_metrics": val_metrics,
        }

        logger.info(
            "  [%s] CV F1-Macro=%.4f ± %.4f | Val Acc=%.4f, P=%.4f, R=%.4f, F1(Fake)=%.4f, Macro-F1=%.4f, AUC=%.4f | %.1fs",
            display_name, row["CV_Mean_F1_Macro"], row["CV_Std_F1_Macro"],
            val_metrics["Accuracy"], val_metrics["Precision_Fake"], val_metrics["Recall_Fake"],
            val_metrics["F1_Fake"], val_metrics["F1_Macro"], val_metrics["ROC_AUC"], elapsed,
        )

    val_df_out = pd.DataFrame(val_rows).sort_values("Val_F1_Macro", ascending=False).reset_index(drop=True)
    val_df_out.to_csv(RESULTS_DIR / f"{results_prefix}validation_results.csv", index=False, encoding="utf-8-sig")
    (RESULTS_DIR / f"{results_prefix}cv_results.json").write_text(
        json.dumps(cv_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if not quick_mode and "logistic_regression" in fitted_pipelines and "svm" in fitted_pipelines:
        top_terms_df = extract_top_tfidf_terms(
            fitted_pipelines["logistic_regression"],
            fitted_pipelines["svm"],
            top_k=25,
        )
        top_terms_df.to_csv(RESULTS_DIR / f"{results_prefix}top_tfidf_features.csv", index=False, encoding="utf-8-sig")

    return val_df_out, cv_summary


def main() -> None:
    ensure_directories()
    if not TRAIN_CSV.exists() or not VAL_CSV.exists():
        raise FileNotFoundError("Split CSVs missing. Run `python src/prepare_splits.py` first.")

    train_df = pd.read_csv(TRAIN_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    val_df = pd.read_csv(VAL_CSV, dtype={"article_id": str, "group_id": str}, keep_default_na=False)
    for d in (train_df, val_df):
        d["label"] = d["label"].astype(int)
        d["has_valid_text_raw"] = d["has_valid_text_raw"].astype(int)
        d["has_valid_text_debiased"] = d["has_valid_text_debiased"].astype(int)
        d["has_valid_text_only"] = d["has_valid_text_only"].astype(int)
        d["has_valid_ocr"] = d["has_valid_ocr"].astype(int)

    # Experiment A (Primary): Multimodal Marathi-Only (title + article_text + image_ocr)
    val_a, _ = run_experiment(
        experiment_name="Exp_A_Multimodal_Marathi_Only",
        text_col="clean_text_raw",
        valid_flag_col="has_valid_text_raw",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_DIR,
        vectorizer_out_path=VECTORIZERS_DIR / "tfidf_vectorizer_exp_a.joblib",
        results_prefix="",
        quick_mode=False,
    )

    # Experiment B (Ablation): Multimodal Debiased (boilerplate & verdict terms scrubbed)
    val_b, _ = run_experiment(
        experiment_name="Exp_B_Multimodal_Debiased",
        text_col="clean_text_debiased",
        valid_flag_col="has_valid_text_debiased",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_DEBIASED_DIR,
        vectorizer_out_path=VECTORIZERS_DIR / "tfidf_vectorizer_exp_b.joblib",
        results_prefix="debiased_",
        quick_mode=False,
    )

    # Modality Ablation (same split): Text-Only vs Image-OCR-Only (fast 3-fold default configs)
    val_to, _ = run_experiment(
        experiment_name="Modality_Text_Only",
        text_col="clean_text_only_raw",
        valid_flag_col="has_valid_text_only",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_ABLATION_DIR / "text_only",
        vectorizer_out_path=VECTORIZERS_DIR / "tfidf_vectorizer_text_only.joblib",
        results_prefix="text_only_",
        quick_mode=True,
    )
    val_ocr, _ = run_experiment(
        experiment_name="Modality_Image_OCR_Only",
        text_col="ocr_clean_marathi",
        valid_flag_col="has_valid_ocr",
        train_df_full=train_df,
        val_df_full=val_df,
        out_models_dir=MODELS_ABLATION_DIR / "ocr_only",
        vectorizer_out_path=VECTORIZERS_DIR / "tfidf_vectorizer_ocr_only.joblib",
        results_prefix="ocr_only_",
        quick_mode=True,
    )

    print("\n" + "=" * 90)
    print("VALIDATION SUMMARY — EXPERIMENT A (Multimodal: Title + Article + Image OCR)")
    print("=" * 90)
    print(val_a[["Model", "CV_Mean_F1_Macro", "Val_Accuracy", "Val_Precision_Fake", "Val_Recall_Fake", "Val_F1_Fake", "Val_F1_Macro", "Val_ROC_AUC"]].to_string(index=False))

    print("\n" + "=" * 90)
    print("VALIDATION SUMMARY — EXPERIMENT B (Multimodal Debiased: Boilerplate Scrubbed)")
    print("=" * 90)
    print(val_b[["Model", "CV_Mean_F1_Macro", "Val_Accuracy", "Val_Precision_Fake", "Val_Recall_Fake", "Val_F1_Fake", "Val_F1_Macro", "Val_ROC_AUC"]].to_string(index=False))

    print("\n" + "=" * 90)
    print("MODALITY ABLATION (VAL) — TEXT-ONLY vs IMAGE-OCR-ONLY")
    print("=" * 90)
    print(pd.concat([val_to, val_ocr], ignore_index=True)[["Experiment", "Model", "Val_Accuracy", "Val_F1_Fake", "Val_F1_Macro", "Val_ROC_AUC"]].to_string(index=False))


if __name__ == "__main__":
    main()
