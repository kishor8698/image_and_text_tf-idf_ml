"""End-to-end sequential runner for Marathi Fake News Detection (Text + Image OCR)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STAGES = [
    ("1/5 Image OCR Extraction", [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "src" / "extract_ocr.py")]),
    ("2/5 Data Audit, Combining & Cleaning", [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "src" / "prepare_data.py")]),
    ("3/5 Leak-Free Stratified 70/15/15 Splits", [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "src" / "prepare_splits.py")]),
    ("4/5 TF-IDF + 5-Model CV Training & Tuning", [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "src" / "train_models.py")]),
    ("5/5 Final Untouched Test Evaluation & Figures", [sys.executable, "-X", "utf8", str(PROJECT_ROOT / "src" / "evaluate_models.py")]),
]


def main() -> None:
    t_total = time.perf_counter()
    for label, cmd in STAGES:
        print("\n" + "#" * 76)
        print(f"# {label}")
        print("#" * 76)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=False)
        if proc.returncode != 0:
            raise SystemExit(f"Stage failed ({label}) with exit code {proc.returncode}")
        print(f"--> Finished [{label}] in {time.perf_counter() - t0:.1f}s")
    print(f"\nALL 5 PIPELINE STAGES COMPLETED in {time.perf_counter() - t_total:.1f}s")


if __name__ == "__main__":
    main()
