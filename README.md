# Marathi Fake News Detection Using Traditional Machine Learning (Multimodal: Text + Image OCR)

A clean, reproducible, leakage-free **multimodal (article text + image OCR)** research pipeline for classifying Marathi news as **Fake (`1`)** or **Real (`0`)** using Devanagari-safe **TF-IDF** features and five traditional Machine Learning algorithms:

1. **XGBoost** — `XGBClassifier (tree_method="hist", colsample_bytree=0.15, max_bin=64)`
2. **Logistic Regression** — `LogisticRegression (solver="lbfgs")`
3. **Support Vector Machine (SVM)** — `CalibratedClassifierCV(LinearSVC, cv=3, method="sigmoid")`
4. **Random Forest** — `RandomForestClassifier`
5. **Decision Tree** — `DecisionTreeClassifier`

> **Modality & Data Integrity:** Combines `title` + `article_text` + **Tesseract v5.5.0 OCR text** extracted from the image file(s) referenced in each row's `image_path` column. Both original Excel files and `Media/` folders inside `Data/` remain **strictly read-only and untouched**.

---

## Class Label Convention

Used consistently across all datasets, splits, vectorizers, models, metrics, classification reports, and figures:

| Numeric Label | Class Name | Role in Binary Metrics & ROC-AUC |
| :---: | :--- | :--- |
| **`0`** | **Real News (`REAL`)** | Negative class |
| **`1`** | **Fake News (`FAKE`)** | **Positive class** (Precision, Recall, F1, ROC-AUC computed with `pos_label=1`) |

---

## Project Structure

```text
image_and_text/
├── Data/                                         # Original Excel files & Media/ (READ-ONLY)
│   ├── Marathi_FakeNews_dataset/
│   │   ├── fake_news_master_dataset.xlsx         # 3,053 rows × 7 cols
│   │   └── Media/                                # 3,053 linked folders (7,888 images, 0–12/article)
│   └── Marathi_RealNews_dataset/
│       ├── real_news_master_dataset.xlsx         # 4,828 rows × 7 cols
│       └── Media/                                # 4,828 linked single images
├── tessdata/                                     # Self-contained Tesseract traineddata
│   ├── mar.traineddata                           # Marathi LSTM model
│   └── eng.traineddata                           # English LSTM model
├── src/
│   ├── __init__.py
│   ├── config.py                                 # Central paths, labels, seeds, OCR, TF-IDF & boilerplate patterns
│   ├── text_preprocessing.py                     # Strictly Marathi/Devanagari-only Unicode cleaning & label mapping
│   ├── extract_ocr.py                            # Parallel, resumable Tesseract OCR linked by Excel image_path
│   ├── prepare_data.py                           # Audit, label map, combine text+OCR, clean, dedup & clustering
│   ├── prepare_splits.py                         # Group-aware stratified 70/15/15 split & zero-leakage audit
│   ├── train_models.py                           # Leak-free TF-IDF Pipelines + 5-fold StratifiedGroupKFold
│   ├── evaluate_models.py                        # Untouched test evaluation, plots & research_summary.xlsx
│   └── run_pipeline.py                           # End-to-end 5-stage sequential runner
├── outputs/
│   ├── dataset_summary/                          # dataset_audit.{json,csv}, label_mapping_log.csv,
│   │                                             #   excluded_rows.csv, near_duplicate_clusters.csv,
│   │                                             #   data_cleaning_log.json, ocr_extraction_summary.json,
│   │                                             #   python_environment.json
│   ├── features/                                 # ocr_per_image.csv (12,716 rows), ocr_per_article.csv (7,881 rows)
│   ├── processed/                                # marathi_news_cleaned.{csv,xlsx}
│   ├── splits/                                   # train/val/test (.csv & .xlsx), split_summary.csv,
│   │                                             #   split_leakage_audit.json
│   ├── vectorizers/                              # tfidf_vectorizer_{exp_a,exp_b,text_only,ocr_only}.joblib
│   ├── models/                                   # Exp A Pipelines (.joblib), debiased/ (Exp B),
│   │                                             #   modality_ablation/{text_only,ocr_only}/
│   ├── results/                                  # CV/val/test CSVs, classification_reports.txt,
│   │                                             #   confusion_matrices.csv, boilerplate_ablation_results.csv,
│   │                                             #   modality_ablation_results.csv, top_tfidf_features.csv,
│   │                                             #   research_summary.xlsx
│   └── figures/                                  # 300-DPI distribution, confusion matrices, ROC curves,
│                                                 #   comparison bars, ablations & Devanagari top terms
├── requirements.txt                              # Exact pinned package versions from existing venv
└── README.md
```

---

## Python Environment & Exact Execution Commands

Uses the **existing `venv`** (Python `3.14.9`). No extra virtual environment was created.

```powershell
# 1. Activate the existing virtual environment
.\venv\Scripts\Activate.ps1

# 2. (Optional) Reinstall exact pinned dependencies inside venv
python -m pip install -r requirements.txt

# 3. Run the entire pipeline end-to-end (OCR is resumable via outputs/features/ocr_per_image.csv)
python -X utf8 src\run_pipeline.py

# Or execute each stage individually:
python -X utf8 src\extract_ocr.py --workers 8
python -X utf8 src\prepare_data.py
python -X utf8 src\prepare_splits.py
python -X utf8 src\train_models.py
python -X utf8 src\evaluate_models.py
```

---

## Dataset Audit, OCR Extraction & Cleaning Summary

| Stage / Statistic | Count / Details |
| :--- | :--- |
| Raw Fake Excel (`fake_news_master_dataset.xlsx`) | `3,053` rows (`marathi.factcrescendo.com`: `2,222`, `www.vishvasnews.com`: `831`) |
| Raw Real Excel (`real_news_master_dataset.xlsx`) | `4,828` rows (`www.lokmat.com`: `4,434`, `deshdoot.com`: `394`) |
| Total raw combined rows | **`7,881`** |
| Real `image_path` normalization | `Marathi_RealNews_Dataset_Final` → `Marathi_RealNews_dataset` (`4,828 / 4,828` resolved) |
| Fake `image_path` resolution | `3,053 / 3,053` folders resolved (`7,888` images; `1,984` multi-image; `10` empty folders) |
| Total linked images processed via Tesseract (`mar+eng`, OEM 1, PSM 3) | **`12,716`** (100% MD5 byte-verified against local Tesseract v5.5.0 cache; `0` missing) |
| Excluded non-fake verdicts (`label_mapping`) | **`39`** (`True`: `33`, `True (सत्य)`: `1`, `Explainer`: `4`, `Insight`: `1`) |
| Excel boolean `False` rows mapped to Fake (`1`) | **`82`** |
| Excluded exact duplicates | **`2`** (`MAR_FAKE_0277`, `MAR_FAKE_1798`) |
| **Final cleaned multimodal dataset** | **`7,840`** (`4,828` Real [`0`, `61.58%`] \| `3,012` Fake [`1`, `38.42%`]) |
| Articles with `≥ 2` Marathi OCR words | **Real: `824` (`17.07%`) \| Fake: `2,243` (`74.47%`)** |
| Median Marathi word count (Text / OCR / Combined) | Real: `261 / 0 / 262` \| Fake: `321 / 22 / 358.5` |
| Near-duplicate clusters (`cosine ≥ 0.90`) | `33` multi-article clusters (`37` pairs) grouped into single splits |
| ASCII/English letters remaining in TF-IDF vocab | **`0`** (enforced by automated assertion in `train_models.py`) |
| Marathi boilerplate/watermark hit rate | Real: **`37.45%`** \| Fake: **`98.87%`** |

> **Transparency note on `MAR_FAKE_0473` (`"Slotssport"`):** This row had `0` Marathi words in `title + article_text` (excluded in the text-only study), but Tesseract OCR produced `3` noisy Devanagari tokens (`कहा शह्ाह घा`) from its image, so it passed the `≥ 2` Marathi-token threshold (`3,012` Fake vs `3,011` in text-only). It is retained unchanged for strict adherence to the automated cleaning rule and noted here for peer-review transparency.

---

## Leak-Free Group-Aware Stratified Splits (70% / 15% / 15%)

Random seed: **`42`**. Verified **`0` cross-split overlap** on `group_id`, `article_id`, and exact combined Marathi text (`outputs/splits/split_leakage_audit.json`).

| Split | Total | % of Total | Real (`0`) | Real % | Fake (`1`) | Fake % | With Valid OCR | Valid OCR % | Unique Groups |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train (70%)** | `5,487` | `69.99%` | `3,379` | `61.58%` | `2,108` | `38.42%` | `2,152` | `39.22%` | `5,464` |
| **Validation (15%)** | `1,177` | `15.01%` | `725` | `61.60%` | `452` | `38.40%` | `459` | `39.00%` | `1,171` |
| **Test (15%)** | `1,176` | `15.00%` | `724` | `61.56%` | `452` | `38.44%` | `456` | `38.78%` | `1,170` |

---

## TF-IDF Feature Extraction & Leak-Free Training

- Devanagari-safe word TF-IDF (`token_pattern=r"[^\s]+"`, `lowercase=False`, `min_df=2`, `max_df=0.95`, `sublinear_tf=True`, `dtype=float32`).
- Linear models evaluated `word(1, 2)` and `word(1, 3)` (`max_features=20,000`); tree-based models used `word(1, 2)` (`max_features=12,000`).
- Vectorizers are fitted **strictly inside scikit-learn `Pipeline`s** on training folds (`StratifiedGroupKFold`, `n_splits=5`) and training data only. The test set remained **completely untouched** until `src/evaluate_models.py`.

---

## Final Results — Held-Out Test Set (`N = 1,176`, `Real = 724`, `Fake = 452`)

### Experiment A — Primary (`Exp_A_Multimodal_Marathi_Only`: Title + Article + Image OCR)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 724 | 0 | 0 | 452 |
| **Logistic Regression** | 0.9991 | 1.0000 | 0.9978 | 0.9989 | 0.9991 | 1.0000 | 724 | 0 | 1 | 451 |
| **Support Vector Machine (SVM)** | 0.9991 | 1.0000 | 0.9978 | 0.9989 | 0.9991 | 1.0000 | 724 | 0 | 1 | 451 |
| **Random Forest** | 0.9983 | 1.0000 | 0.9956 | 0.9978 | 0.9982 | 1.0000 | 724 | 0 | 2 | 450 |
| **Decision Tree** | 0.9906 | 0.9911 | 0.9845 | 0.9878 | 0.9901 | 0.9895 | 720 | 4 | 7 | 445 |

### Experiment B — Ablation (`Exp_B_Multimodal_Debiased`: Boilerplate & Verdict Terms Scrubbed)

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Support Vector Machine (SVM)** | **0.9991** | **1.0000** | **0.9978** | **0.9989** | **0.9991** | **1.0000** | 724 | 0 | 1 | 451 |
| **Logistic Regression** | **0.9991** | **1.0000** | **0.9978** | **0.9989** | **0.9991** | 0.9999 | 724 | 0 | 1 | 451 |
| **XGBoost** | 0.9983 | 0.9978 | 0.9978 | 0.9978 | 0.9982 | 1.0000 | 723 | 1 | 1 | 451 |
| **Random Forest** | 0.9983 | 1.0000 | 0.9956 | 0.9978 | 0.9982 | 0.9999 | 724 | 0 | 2 | 450 |
| **Decision Tree** | 0.9745 | 0.9607 | 0.9735 | 0.9670 | 0.9731 | 0.9742 | 706 | 18 | 12 | 440 |

### Modality Ablation (Same Held-Out Test Split)

| Modality | Test N | Best Model | Accuracy | F1 (Fake) | Macro-F1 | ROC-AUC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Multimodal (Text + OCR)** | `1,176` | **XGBoost** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Text-Only (Title + Body)** | `1,176` | XGBoost | 0.9991 | 0.9989 | 0.9991 | 1.0000 |
| **Image-OCR-Only** | `456` | SVM | 0.9101 | 0.9376 | 0.8884 | 0.9559 |

Every single model improved when combining **Text + Image OCR** over **Text-Only** (Macro-F1 deltas: Decision Tree `+0.0045`, Logistic Regression `+0.0036`, Random Forest `+0.0027`, SVM `+0.0018`, XGBoost `+0.0009`), and outperformed **Image-OCR-Only** by `+0.11–0.15` Macro-F1.

---

## Ph.D. Research Interpretation & Critical Caution

> **Why did `Exp A` reach `0.990–1.000` Macro-F1?** Do **not** claim Marathi fake news detection is "solved." Inspection of `outputs/figures/top_tfidf_terms.png` and corpus diagnostics exposes three important **dataset-level confounding factors** to highlight in your paper:

1. **Fact-check publisher & verdict leakage (Exp A):** Top Fake-class terms are debunking phrases (`व्हायरल`, `पडताळणी`, `तथ्य`, `दावा`, `फॅक्ट`, `तथ्य पडताळणी`, `निष्कर्ष`), while Real-class terms include portal branding (`लोकमत न्यूज`, `लोकमत`).
2. **Genre & discourse shift persists after scrubbing (Exp B):** Removing publisher names, verification workflow phrases, and verdict terms lowered Decision Tree Macro-F1 by **`-0.0170`** (`0.9901 → 0.9731`), yet linear/ensemble models remained at `0.9982–0.9991` because Fake documents are *fact-check debunking articles* (`व्हायरल`, `फोटो`, `दावा`, `व्हिडिओ`, `सोशल`, `पोस्ट`, `शेअर`) while Real documents are *regional news reports* (`पुणे`, `दाखल`, `म्हणाले`, `सुरू`, `मागणी`, `पवार`).
3. **Multimodal OCR-coverage asymmetry:** `74.47%` of Fake articles (screenshots/graphics/fact-check cards) carry `≥ 2` Marathi OCR words versus `17.07%` of Real articles (editorial photographs). Even inside the OCR-only subset (`N = 456`), SVM achieved `0.8884` Macro-F1 (`0.9559` AUC) — consistent with the companion `visual/` study.
4. **Recommended next steps for your Ph.D. thesis:**
   - Extract *only the quoted viral claim* (not the fact-checker's debunking narrative) for Fake articles, or add genre-matched Real articles.
   - Perform **cross-publisher / leave-one-domain-out** evaluation (train on `Fact Crescendo` + `Lokmat`, test on `Vishvas News` + `Deshdoot`).
   - Benchmark fine-tuned Marathi transformers (`MuRIL`, `IndicBERT`, `XLM-RoBERTa`) and vision-language models (`CLIP`/ViT fusion) against this reproducible TF-IDF baseline.

---

## Key Deliverables for Your Ph.D. Research

- **Executive Excel Workbook:** `outputs/results/research_summary.xlsx` (Overview, Dataset Audit, Label Mapping Log, Split Summary, Exp A & Exp B CV/Val/Test/CMs, Boilerplate Ablation, Modality Ablation, Top TF-IDF Terms)
- **300-DPI Visualizations:** `outputs/figures/` (`dataset_distribution.png`, individual + grid confusion matrices for Exp A & B, `roc_curves.png`, `debiased_roc_curves.png`, `model_comparison_bars.png`, `debiased_model_comparison_bars.png`, `ablation_raw_vs_debiased.png`, `modality_ablation.png`, `top_tfidf_terms.png`, `debiased_top_tfidf_terms.png`)
- **Classification Reports:** `outputs/results/classification_reports.txt`, `debiased_classification_reports.txt`, `text_only_classification_reports.txt`, `ocr_only_classification_reports.txt`
- **Saved Vectorizers & Models:** `outputs/vectorizers/*.joblib` and `outputs/models/**/*.joblib`
# image_and_text_tf-idf_ml
