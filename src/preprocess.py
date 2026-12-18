"""Calibrate adaptive CLAHE on the training split and build the ablation variants.

    none      grayscale image, no enhancement
    fixed     CLAHE with clipLimit=2.0, 8x8 tiles
    adaptive  CLAHE with a per-image clip limit (src/adaptive_clahe.py)

Writes to Processed_Dataset/ (or Processed_Dataset/smoke/ with --smoke):
<variant>/{train,test}/{class}/*.png, clahe_thresholds.json and
adaptive_decision_log.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from pathlib import Path

import cv2

from adaptive_clahe import AdaptiveCLAHE, fit_thresholds_from_dataset
from data import ROOT, check_split, count_images, dataset_dir

VARIANTS = ("none", "fixed", "adaptive")
FIXED_CLIP = 2.0
TILE_GRID = (8, 8)


def processed_dir(smoke: bool) -> Path:
    base = ROOT / "Processed_Dataset"
    return base / "smoke" if smoke else base


def _process_one(path: Path, src: Path, out: Path, processor: AdaptiveCLAHE) -> dict:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        # Skipping it would silently change the split.
        raise RuntimeError(f"unreadable image: {path}")

    adaptive, info = processor.process(gray)
    fixed = cv2.createCLAHE(clipLimit=FIXED_CLIP, tileGridSize=TILE_GRID).apply(gray)

    relative = path.relative_to(src)
    for variant, image in zip(VARIANTS, (gray, fixed, adaptive)):
        # One channel is enough: the model repeats it to three.
        if not cv2.imwrite(str(out / variant / relative), image):
            raise RuntimeError(f"could not write {out / variant / relative}")
    return {"category": relative.parent.as_posix(), "filename": path.name, **info}


def build(smoke: bool = False) -> Path:
    src, out = dataset_dir(smoke), processed_dir(smoke)
    if not src.exists():
        raise SystemExit(f"{src} not found. Run src/data.py first.")
    check_split(count_images(src), smoke)

    # Training images only, so nothing about the test set reaches the thresholds.
    params = fit_thresholds_from_dataset(sorted(glob(str(src / "train" / "*" / "*.png"))))
    processor = AdaptiveCLAHE.from_params(params)

    for variant in VARIANTS:
        shutil.rmtree(out / variant, ignore_errors=True)
    images = sorted(src.glob("*/*/*.png"))
    for folder in {p.parent.relative_to(src) for p in images}:
        for variant in VARIANTS:
            (out / variant / folder).mkdir(parents=True)

    with open(out / "clahe_thresholds.json", "w") as f:
        json.dump(params, f, indent=2)

    print(f"Building {', '.join(VARIANTS)} for {len(images)} images ...")
    rows = []
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as pool:
        for row in pool.map(lambda p: _process_one(p, src, out, processor), images):
            rows.append(row)
            if len(rows) % 100 == 0:
                print(f"  {len(rows)}/{len(images)}")

    with open(out / "adaptive_decision_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    clips = [r["clip_limit"] for r in rows]
    skipped = sum(not r["applied"] for r in rows)
    print(f"clip limit: min={min(clips):.2f} max={max(clips):.2f} "
          f"mean={sum(clips) / len(clips):.2f}; skipped {skipped}/{len(rows)}")
    print(f"Wrote {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--smoke", action="store_true", help="use the 40/16 subset")
    build(parser.parse_args().smoke)
