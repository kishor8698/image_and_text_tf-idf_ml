"""Parallel, resumable Marathi + English OCR extraction linked strictly by Excel `image_path`.

Dataset structure handled:
- Fake News (label = 1): `image_path` points to a folder (e.g., `Marathi_FakeNews_dataset\\Media\\post-22874`)
  containing 0 to 12 images. Every valid image inside the folder is OCR'd in deterministic
  filename order and concatenated into ONE `image_text` field per article to prevent
  cross-image data leakage between train/validation/test splits.
- Real News (label = 0): `image_path` points to a single image file (after normalizing
  `Marathi_RealNews_Dataset_Final` -> `Marathi_RealNews_dataset`).

Features:
- Resolves every row strictly from the Excel `image_path` column (ignores unreferenced disk files).
- Skips tiny emoji/icon images (< MIN_IMAGE_DIM) and records missing/empty folders transparently.
- Pipes preprocessed grayscale PNG bytes directly to Tesseract v5.5.0 via stdin/stdout for
  thread safety, speed, and clean UTF-8 handling on Windows.
- Checkpoints per-image OCR results to `outputs/features/ocr_per_image.csv` (resumable).
- Optional `--seed-cache <ocr_csv> --seed-root <project_root>` flag verifies exact byte-for-byte
  MD5 hashes against an existing Tesseract OCR CSV (same engine/traineddata/parameters) and only
  reuses exact-match entries; any unmatched image is processed live by Tesseract.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    CHECKPOINT_EVERY,
    DATA_DIR,
    FAKE_EXCEL_PATH,
    IMAGE_PATH_REPLACEMENTS,
    MAX_IMAGE_SIDE,
    MIN_IMAGE_DIM,
    MIN_UPSCALE_WIDTH,
    OCR_LANG,
    OCR_OEM,
    OCR_PER_ARTICLE_CSV,
    OCR_PER_IMAGE_CSV,
    OCR_PSM,
    OCR_SUMMARY_JSON,
    OCR_TIMEOUT_SEC,
    OCR_WORKERS,
    REAL_EXCEL_PATH,
    SUPPORTED_EXTENSIONS,
    TESSDATA_DIR,
    TESSERACT_CMD,
    ensure_directories,
)
from src.text_preprocessing import clean_marathi_text, normalize_unicode

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def verify_tesseract_setup() -> None:
    """Confirm Tesseract executable and Marathi+English traineddata are available."""
    if not TESSERACT_CMD.exists():
        raise FileNotFoundError(f"Tesseract executable not found at: {TESSERACT_CMD}")
    for lang in OCR_LANG.split("+"):
        traineddata = TESSDATA_DIR / f"{lang}.traineddata"
        if not traineddata.exists():
            raise FileNotFoundError(
                f"Missing Tesseract traineddata file: {traineddata}. "
                f"Place mar.traineddata and eng.traineddata inside {TESSDATA_DIR}."
            )


def normalize_excel_image_path(raw_path: str) -> Path:
    """Resolve an Excel `image_path` string to a concrete path inside Data/."""
    s = str(raw_path or "").strip()
    for src, dst in IMAGE_PATH_REPLACEMENTS.items():
        s = s.replace(src, dst)
    return DATA_DIR / PureWindowsPath(s)


def discover_linked_images() -> Tuple[List[Dict], List[Dict]]:
    """Read both Excel files and list every linked image file per article_id."""
    fake_df = pd.read_excel(FAKE_EXCEL_PATH, usecols=["article_id", "image_path"])
    real_df = pd.read_excel(REAL_EXCEL_PATH, usecols=["article_id", "image_path"])

    tasks: List[Dict] = []
    article_meta: List[Dict] = []

    for source_name, df in (("fake_dataset", fake_df), ("real_dataset", real_df)):
        for _, row in df.iterrows():
            article_id = str(row["article_id"]).strip()
            raw_ip = "" if pd.isna(row["image_path"]) else str(row["image_path"]).strip()
            resolved = normalize_excel_image_path(raw_ip) if raw_ip else None

            img_files: List[Path] = []
            path_status = "ok"

            if not raw_ip or resolved is None:
                path_status = "empty_image_path"
            elif resolved.is_dir():
                img_files = sorted(
                    p for p in resolved.iterdir()
                    if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
                )
                if not img_files:
                    path_status = "empty_folder"
            elif resolved.is_file():
                if resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
                    img_files = [resolved]
                else:
                    path_status = f"unsupported_ext:{resolved.suffix.lower()}"
            else:
                path_status = "missing_path"

            article_meta.append(
                {
                    "article_id": article_id,
                    "source_dataset": source_name,
                    "excel_image_path": raw_ip,
                    "n_images_linked": len(img_files),
                    "path_status": path_status,
                }
            )

            for img_path in img_files:
                rel_posix = img_path.relative_to(DATA_DIR).as_posix()
                tasks.append(
                    {
                        "article_id": article_id,
                        "source_dataset": source_name,
                        "image_rel_path": rel_posix,
                        "abs_path": img_path,
                    }
                )

    return tasks, article_meta


def md5_file(path: Path) -> str:
    """Compute hexadecimal MD5 digest of a file."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_seed_md5_index(seed_csv: Path, seed_root: Path) -> Dict[int, List[Tuple[Path, Dict]]]:
    """Index existing Tesseract OCR cache rows by file byte size for fast MD5 verification."""
    logger.info("Loading optional seed OCR cache: %s", seed_csv)
    df = pd.read_csv(seed_csv, keep_default_na=False)
    by_size: Dict[int, List[Tuple[Path, Dict]]] = {}
    indexed = 0
    for row in df.to_dict(orient="records"):
        raw_rel = str(row.get("image_rel_path", "")).strip()
        if not raw_rel:
            continue
        fp = seed_root / PureWindowsPath(raw_rel)
        if fp.is_file():
            sz = fp.stat().st_size
            by_size.setdefault(sz, []).append((fp, row))
            indexed += 1
    logger.info("Indexed %d existing image files across %d distinct byte sizes.", indexed, len(by_size))
    return by_size


def preprocess_image_for_ocr(img_path: Path) -> Tuple[Optional[bytes], int, int, str, str]:
    """Load, orient, grayscale, and scale image to PNG bytes suitable for Tesseract."""
    try:
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, im).convert("L")
            else:
                im = im.convert("L")
            w, h = im.size
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                return None, w, h, "skipped_tiny", ""
            if max(w, h) > MAX_IMAGE_SIDE:
                im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
            elif w < MIN_UPSCALE_WIDTH:
                scale = MIN_UPSCALE_WIDTH / max(1, w)
                new_h = max(1, int(round(h * scale)))
                if new_h <= MAX_IMAGE_SIDE:
                    im = im.resize((MIN_UPSCALE_WIDTH, new_h), Image.Resampling.BICUBIC)
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            return buf.getvalue(), w, h, "ok", ""
    except Exception as exc:
        return None, 0, 0, f"error_open:{type(exc).__name__}", str(exc)


def run_tesseract_on_bytes(png_bytes: bytes) -> Tuple[str, str, str]:
    """Run Tesseract OCR on PNG bytes via stdin/stdout."""
    cmd = [
        str(TESSERACT_CMD),
        "stdin",
        "stdout",
        "--tessdata-dir",
        str(TESSDATA_DIR),
        "-l",
        OCR_LANG,
        "--oem",
        str(OCR_OEM),
        "--psm",
        str(OCR_PSM),
    ]
    try:
        proc = subprocess.run(
            cmd,
            input=png_bytes,
            capture_output=True,
            timeout=OCR_TIMEOUT_SEC,
            check=False,
        )
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[:300]
            return "", f"error_tesseract:{proc.returncode}", err
        text = proc.stdout.decode("utf-8", errors="replace").strip()
        return text, "ok", ""
    except subprocess.TimeoutExpired:
        return "", "error_timeout", f"Timed out after {OCR_TIMEOUT_SEC}s"
    except Exception as exc:
        return "", f"error_exec:{type(exc).__name__}", str(exc)


def process_one_image(task: Dict) -> Dict:
    """Execute preprocessing + Tesseract OCR for a single image task."""
    png_bytes, w, h, status, err = preprocess_image_for_ocr(task["abs_path"])
    raw_text = ""
    if status == "ok" and png_bytes is not None:
        raw_text, status, err = run_tesseract_on_bytes(png_bytes)
    return {
        "article_id": task["article_id"],
        "source_dataset": task["source_dataset"],
        "image_rel_path": task["image_rel_path"],
        "width": int(w),
        "height": int(h),
        "status": status,
        "raw_text": normalize_unicode(raw_text).replace("\r", " ").replace("\n", " "),
        "ocr_origin": "tesseract_live",
        "error_detail": err,
    }


def flush_checkpoint(records: List[Dict], path: Path) -> None:
    """Persist per-image OCR records safely to CSV."""
    df = pd.DataFrame(records)
    tmp_path = path.with_suffix(".csv.tmp")
    df.to_csv(tmp_path, index=False, encoding="utf-8-sig")
    tmp_path.replace(path)


def aggregate_per_article(per_image_df: pd.DataFrame, article_meta: List[Dict]) -> pd.DataFrame:
    """Aggregate per-image OCR records into exactly one row per Excel article_id."""
    grouped: Dict[str, Dict] = {}
    if not per_image_df.empty:
        per_image_df = per_image_df.sort_values(["article_id", "image_rel_path"])
        for aid, grp in per_image_df.groupby("article_id", sort=False):
            ok_mask = grp["status"] == "ok"
            skipped_tiny = int((grp["status"] == "skipped_tiny").sum())
            errors = int(grp["status"].astype(str).str.startswith("error_").sum())
            raw_parts = [
                str(t).strip()
                for t in grp.loc[ok_mask, "raw_text"].fillna("").astype(str)
                if str(t).strip()
            ]
            combined_raw = " ".join(raw_parts)
            clean_ocr_raw = clean_marathi_text(combined_raw, strip_watermarks=False)
            clean_ocr_deb = clean_marathi_text(combined_raw, strip_watermarks=True)
            grouped[str(aid)] = {
                "n_images_ok": int(ok_mask.sum()),
                "n_images_skipped_tiny": skipped_tiny,
                "n_images_error": errors,
                "ocr_raw_text": combined_raw,
                "ocr_clean_marathi": clean_ocr_raw,
                "ocr_clean_marathi_debiased": clean_ocr_deb,
                "ocr_marathi_word_count": len(clean_ocr_raw.split()) if clean_ocr_raw else 0,
            }

    rows = []
    for meta in article_meta:
        aid = meta["article_id"]
        g = grouped.get(
            aid,
            {
                "n_images_ok": 0,
                "n_images_skipped_tiny": 0,
                "n_images_error": 0,
                "ocr_raw_text": "",
                "ocr_clean_marathi": "",
                "ocr_clean_marathi_debiased": "",
                "ocr_marathi_word_count": 0,
            },
        )
        rows.append({**meta, **g})

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Marathi+English OCR from Excel-linked images.")
    parser.add_argument("--workers", type=int, default=OCR_WORKERS, help="Parallel Tesseract workers.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--seed-cache", type=Path, default=None, help="Optional existing ocr_per_image.csv to verify via MD5.")
    parser.add_argument("--seed-root", type=Path, default=None, help="Project root for resolving relative paths in --seed-cache.")
    args = parser.parse_args()

    ensure_directories()
    verify_tesseract_setup()

    t0 = time.perf_counter()
    tasks, article_meta = discover_linked_images()
    if args.max_images is not None:
        tasks = tasks[: args.max_images]
    logger.info("Discovered %d linked image files across %d Excel rows.", len(tasks), len(article_meta))

    # Load existing local checkpoint for resumability
    records_by_key: Dict[str, Dict] = {}
    if OCR_PER_IMAGE_CSV.exists():
        existing_df = pd.read_csv(OCR_PER_IMAGE_CSV, keep_default_na=False)
        for row in existing_df.to_dict(orient="records"):
            records_by_key[str(row["image_rel_path"])] = row
        logger.info("Resuming from %d cached image OCR rows in %s.", len(records_by_key), OCR_PER_IMAGE_CSV)

    # Optional MD5-verified seed cache (never reuses unverified paths)
    seeded_count = 0
    if args.seed_cache is not None and args.seed_root is not None:
        if not args.seed_cache.exists():
            raise FileNotFoundError(f"Seed cache not found: {args.seed_cache}")
        seed_index = build_seed_md5_index(args.seed_cache, args.seed_root)
        seed_md5_memo: Dict[Path, str] = {}
        missing_before_seed = [t for t in tasks if t["image_rel_path"] not in records_by_key]
        logger.info("Checking MD5 byte-equality for %d pending images against seed cache...", len(missing_before_seed))
        for t in tqdm(missing_before_seed, desc="MD5-verify seed cache", unit="img"):
            fp: Path = t["abs_path"]
            cands = seed_index.get(fp.stat().st_size)
            if not cands:
                continue
            target_md5 = md5_file(fp)
            for cand_path, cand_row in cands:
                cand_md5 = seed_md5_memo.get(cand_path)
                if cand_md5 is None:
                    cand_md5 = md5_file(cand_path)
                    seed_md5_memo[cand_path] = cand_md5
                if cand_md5 == target_md5:
                    records_by_key[t["image_rel_path"]] = {
                        "article_id": t["article_id"],
                        "source_dataset": t["source_dataset"],
                        "image_rel_path": t["image_rel_path"],
                        "width": int(float(cand_row.get("width", 0) or 0)),
                        "height": int(float(cand_row.get("height", 0) or 0)),
                        "status": str(cand_row.get("status", "ok")),
                        "raw_text": normalize_unicode(str(cand_row.get("raw_text", ""))).replace("\r", " ").replace("\n", " "),
                        "ocr_origin": "tesseract_md5_verified_seed",
                        "error_detail": str(cand_row.get("error_detail", "")),
                    }
                    seeded_count += 1
                    break
        logger.info("MD5-verified seed matched %d / %d pending images.", seeded_count, len(missing_before_seed))
        if seeded_count > 0:
            flush_checkpoint(list(records_by_key.values()), OCR_PER_IMAGE_CSV)

    # Run Tesseract live on any remaining pending images
    pending = [t for t in tasks if t["image_rel_path"] not in records_by_key]
    logger.info("Running live Tesseract (%s, oem=%d, psm=%d, workers=%d) on %d images.", OCR_LANG, OCR_OEM, OCR_PSM, args.workers, len(pending))

    completed_new = 0
    if pending:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(process_one_image, task): task for task in pending}
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Tesseract OCR", unit="img"):
                rec = fut.result()
                records_by_key[rec["image_rel_path"]] = rec
                completed_new += 1
                if completed_new % CHECKPOINT_EVERY == 0:
                    flush_checkpoint(list(records_by_key.values()), OCR_PER_IMAGE_CSV)
        flush_checkpoint(list(records_by_key.values()), OCR_PER_IMAGE_CSV)

    # Keep only records linked to current Excel rows for article aggregation
    linked_keys = {t["image_rel_path"] for t in tasks}
    linked_records = [records_by_key[k] for k in sorted(linked_keys) if k in records_by_key]
    per_image_df = pd.DataFrame(linked_records)
    per_article_df = aggregate_per_article(per_image_df, article_meta)
    per_article_df.to_csv(OCR_PER_ARTICLE_CSV, index=False, encoding="utf-8-sig")

    elapsed = round(time.perf_counter() - t0, 2)
    status_counts = per_image_df["status"].value_counts().to_dict() if not per_image_df.empty else {}
    origin_counts = per_image_df["ocr_origin"].value_counts().to_dict() if not per_image_df.empty else {}

    summary = {
        "tesseract_cmd": str(TESSERACT_CMD),
        "ocr_lang": OCR_LANG,
        "ocr_oem": OCR_OEM,
        "ocr_psm": OCR_PSM,
        "min_image_dim": MIN_IMAGE_DIM,
        "max_image_side": MAX_IMAGE_SIDE,
        "min_upscale_width": MIN_UPSCALE_WIDTH,
        "total_excel_rows": len(article_meta),
        "total_linked_images": len(tasks),
        "seeded_md5_verified": seeded_count,
        "processed_live_this_run": completed_new,
        "image_status_counts": status_counts,
        "image_origin_counts": origin_counts,
        "fake_articles_with_marathi_ocr": int(
            ((per_article_df["source_dataset"] == "fake_dataset") & (per_article_df["ocr_marathi_word_count"] > 0)).sum()
        ),
        "real_articles_with_marathi_ocr": int(
            ((per_article_df["source_dataset"] == "real_dataset") & (per_article_df["ocr_marathi_word_count"] > 0)).sum()
        ),
        "fake_articles_empty_folder": int(
            ((per_article_df["source_dataset"] == "fake_dataset") & (per_article_df["path_status"] == "empty_folder")).sum()
        ),
        "elapsed_sec": elapsed,
    }
    OCR_SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    logger.info("OCR complete in %.1fs | Linked=%d | Seeded=%d | Live=%d", elapsed, len(tasks), seeded_count, completed_new)
    logger.info("Articles with >=1 Marathi OCR word — Fake: %d | Real: %d", summary["fake_articles_with_marathi_ocr"], summary["real_articles_with_marathi_ocr"])
    logger.info("Saved %s and %s", OCR_PER_IMAGE_CSV, OCR_PER_ARTICLE_CSV)


if __name__ == "__main__":
    main()
