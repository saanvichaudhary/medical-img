"""
build_variants.py — calibrate adaptive CLAHE and materialise the three
preprocessing variants that Experiments E0/E1/E2 compare.

    none      raw image, no CLAHE                      (E0, the new reference)
    fixed     clipLimit=2.0, 8x8 — the field default   (E1, your real comparator)
    adaptive  per-image clip limit from Q              (E2, Contribution #1)

Thresholds are fitted on the TRAINING SPLIT ONLY, read from split_manifest.json.
Calibrating on anything else invalidates the "data-driven, not hand-picked"
claim, which is the whole basis of Contribution #1.

Also writes adaptive_decision_log.csv — one row per image with its Q score and
chosen clip limit. That file IS paper Figure 2. Don't lose it.

Usage
-----
    python -m scripts.build_variants --manifest configs/split_manifest.json --out-root variants
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import cv2
import numpy as np

from tb.adaptive_clahe import AdaptiveCLAHE, fit_thresholds_from_dataset
from scripts.setup_data import find_dir

FIXED_CLIP = 2.0
TILE_GRID = (8, 8)
OUT_SIZE = 224          # matches the VGG19 input; resize once here, not every epoch
VARIANTS = ("none", "fixed", "adaptive")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="configs/split_manifest.json")
    ap.add_argument("--out-root", default="variants")
    ap.add_argument("--data-root", default=None,
                    help="dataset folder, if not at the paths in the manifest")
    ap.add_argument("--size", type=int, default=OUT_SIZE)
    args = ap.parse_args()

    with open(args.manifest) as f:
        manifest = json.load(f)
    records = manifest["records"]
    if args.data_root:      # the manifest stores the paths of the machine that split
        img_dir = find_dir(args.data_root, "CXR_png")
        if img_dir is None:
            raise SystemExit(f"could not find CXR_png under {args.data_root}")
        for r in records:
            r["path"] = os.path.join(img_dir, r["filename"])

    train_paths = [r["path"] for r in records if r["split"] == "train"]
    print(f"calibration set: {len(train_paths)} training images "
          f"(val/test deliberately excluded)\n")

    params = fit_thresholds_from_dataset(train_paths)
    os.makedirs(args.out_root, exist_ok=True)
    thr_path = os.path.join(args.out_root, "clahe_thresholds.json")
    with open(thr_path, "w") as f:
        json.dump(params, f, indent=2)
    print(f"\nwrote {thr_path}")

    proc = AdaptiveCLAHE.from_params(params)
    fixed_op = cv2.createCLAHE(clipLimit=FIXED_CLIP, tileGridSize=TILE_GRID)

    for v in VARIANTS:
        os.makedirs(os.path.join(args.out_root, v), exist_ok=True)

    log_rows = []
    for i, r in enumerate(records, 1):
        gray = cv2.imread(r["path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"  !! unreadable, skipping: {r['filename']}")
            continue

        adapt, info = proc.process(gray)
        images = {"none": gray, "fixed": fixed_op.apply(gray), "adaptive": adapt}

        for v, img in images.items():
            out = cv2.resize(img, (args.size, args.size), interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(args.out_root, v, r["filename"]), out)

        log_rows.append(dict(
            filename=r["filename"], split=r["split"], source=r["source"],
            label=r["label"], contrast=round(info["contrast"], 5),
            entropy=round(info["entropy"], 4), Q=round(info["Q"], 5),
            clip_limit=round(info["clip_limit"], 3), applied=int(info["applied"]),
        ))

        if i % 100 == 0:
            print(f"  {i}/{len(records)}")

    log_path = os.path.join(args.out_root, "adaptive_decision_log.csv")
    with open(log_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rows[0].keys()))
        w.writeheader()
        w.writerows(log_rows)

    clips = np.array([r["clip_limit"] for r in log_rows], dtype=float)
    qs = np.array([r["Q"] for r in log_rows], dtype=float)
    print("\n" + "-" * 58)
    print(f"images processed     : {len(log_rows)}")
    print(f"Q  min/mean/max      : {qs.min():.3f} / {qs.mean():.3f} / {qs.max():.3f}")
    print(f"clip min/mean/max    : {clips.min():.2f} / {clips.mean():.2f} / {clips.max():.2f}")
    print(f"skipped (clip = 0)   : {(clips == 0).sum()}/{len(clips)} "
          f"({100 * (clips == 0).mean():.1f}%)")
    print(f"clamped to max (4.0) : {(clips >= 3.999).sum()}")
    print("-" * 58)

    for split in ("train", "val", "test"):
        sub = [r for r in log_rows if r["split"] == split]
        sk = sum(1 for r in sub if r["clip_limit"] == 0)
        print(f"  {split:<6} skip rate: {100*sk/max(len(sub),1):.1f}%")
    for src in ("montgomery", "shenzhen"):
        sub = [r for r in log_rows if r["source"] == src]
        if not sub:
            continue
        sk = sum(1 for r in sub if r["clip_limit"] == 0)
        mq = np.mean([r["Q"] for r in sub])
        print(f"  {src:<11} mean Q={mq:.3f}  skip rate={100*sk/len(sub):.1f}%")

    print("\nIf the two hospitals have very different mean Q, say so in the paper — "
          "it is direct evidence that a single global clip limit is wrong.")
    print(f"\nwrote {log_path}   <- this is Figure 2's data")


if __name__ == "__main__":
    main()
