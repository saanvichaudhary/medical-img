"""
setup_data.py — build ONE reproducible split and never split again.

1. Filenames are sorted, so the split is identical across runs and machines.
   (`os.listdir()` order would change it even with a fixed seed.)
2. The split is 70/15/15, with a real validation set. Checkpoints and
   thresholds are chosen there, never on test.
3. Source is parsed from the filename and the split is stratified on (source, label), so every split
   has both hospitals in the same proportion — and Experiment E6
   (train on one hospital, test on the other) becomes a one-line config.

Output: split_manifest.json. Every downstream script reads that file and
nothing else. If it doesn't exist, nothing runs.

Usage
-----
    python -m scripts.setup_data --data-root "$KAGGLE_PATH" --out configs/split_manifest.json
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

from sklearn.model_selection import train_test_split

VAL_FRAC = 0.15
TEST_FRAC = 0.15
SPLIT_SEED = 42

SOURCE_PREFIX = {"CHNCXR": "shenzhen", "MCUCXR": "montgomery"}


def find_dir(root: str, name: str) -> str | None:
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            if d.lower() == name.lower():
                return os.path.join(dirpath, d)
    return None


def parse_record(filename: str) -> dict | None:
    """CHNCXR_0001_0.png -> shenzhen / normal.  MCUCXR_0042_1.png -> montgomery / tb."""
    stem = os.path.splitext(filename)[0]
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    source = SOURCE_PREFIX.get(parts[0])
    if source is None:
        return None
    if parts[-1] == "0":
        label = 0
    elif parts[-1] == "1":
        label = 1
    else:
        return None
    return dict(filename=filename, stem=stem, source=source, label=label)


def index_masks(mask_dir: str | None) -> dict[str, str]:
    """Map image stem -> mask filename. Shenzhen masks carry a _mask suffix."""
    if not mask_dir or not os.path.isdir(mask_dir):
        return {}
    out = {}
    for f in os.listdir(mask_dir):
        if not f.lower().endswith((".png", ".jpg")):
            continue
        stem = os.path.splitext(f)[0]
        out[stem.removesuffix("_mask")] = f
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True,
                    help="kagglehub path for nikhilpandey360/chest-xray-masks-and-labels")
    ap.add_argument("--out", default="configs/split_manifest.json")
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = ap.parse_args()

    img_dir = find_dir(args.data_root, "CXR_png")
    if img_dir is None:
        raise SystemExit(f"could not find CXR_png under {args.data_root}")
    mask_dir = find_dir(args.data_root, "masks")
    masks = index_masks(mask_dir)

    print(f"images : {img_dir}")
    print(f"masks  : {mask_dir}  ({len(masks)} indexed)")

    records = []
    skipped = []
    for f in sorted(os.listdir(img_dir)):          # sorted == reproducible
        if not f.lower().endswith(".png"):
            continue
        rec = parse_record(f)
        if rec is None:
            skipped.append(f)
            continue
        rec["path"] = os.path.join(img_dir, f)
        rec["mask"] = os.path.join(mask_dir, masks[rec["stem"]]) if rec["stem"] in masks else None
        rec["has_mask"] = rec["mask"] is not None
        records.append(rec)

    if skipped:
        print(f"skipped {len(skipped)} unparseable filenames, e.g. {skipped[:3]}")
    if not records:
        raise SystemExit("no usable images found")

    # ---- stratify on (source, label) jointly -----------------------------
    strata = [f"{r['source']}|{r['label']}" for r in records]

    train_val, test = train_test_split(
        records, test_size=TEST_FRAC, random_state=args.seed, stratify=strata)
    strata_tv = [f"{r['source']}|{r['label']}" for r in train_val]
    val_rel = VAL_FRAC / (1.0 - TEST_FRAC)
    train, val = train_test_split(
        train_val, test_size=val_rel, random_state=args.seed, stratify=strata_tv)

    for split, rows in (("train", train), ("val", val), ("test", test)):
        for r in rows:
            r["split"] = split

    records.sort(key=lambda r: r["filename"])

    # ---- report ----------------------------------------------------------
    print("\n" + "-" * 62)
    print(f"{'split':<8}{'n':>6}{'normal':>9}{'tb':>7}{'montg':>8}{'shenz':>8}{'masks':>8}")
    print("-" * 62)
    for split in ("train", "val", "test"):
        rows = [r for r in records if r["split"] == split]
        c = Counter()
        for r in rows:
            c[r["label"]] += 1
            c[r["source"]] += 1
            c["mask"] += int(r["has_mask"])
        print(f"{split:<8}{len(rows):>6}{c[0]:>9}{c[1]:>7}"
              f"{c['montgomery']:>8}{c['shenzhen']:>8}{c['mask']:>8}")
    print("-" * 62)
    print(f"{'total':<8}{len(records):>6}")

    n_mask = sum(r["has_mask"] for r in records)
    print(f"\nmask coverage: {n_mask}/{len(records)} ({100*n_mask/len(records):.1f}%)")
    print("  -> Grad-CAM / lung-overlap evaluation runs on the masked subset only.")
    print("     State that coverage number explicitly in the paper.")

    manifest = dict(
        seed=args.seed,
        image_dir=img_dir,
        mask_dir=mask_dir,
        fractions=dict(train=1 - VAL_FRAC - TEST_FRAC, val=VAL_FRAC, test=TEST_FRAC),
        n_total=len(records),
        mask_coverage=n_mask,
        records=records,
    )
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=1)
    print(f"\nwrote {args.out}")
    print("Every downstream script reads this file. Do not re-split anywhere else.")


if __name__ == "__main__":
    main()
