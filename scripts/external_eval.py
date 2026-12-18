"""
external_eval.py — inference-only evaluation on an independent TB cohort.

Tests the failure-detectability criterion on data from a genuinely separate
collection effort, not a second hospital inside the same curated release. No
training: the saved best.weights.h5 files are reloaded and applied.

PRE-REGISTERED PREDICTION (write this down before you look at the output):
    detection AUC between 0.63 and 0.75 — i.e. between the severe-shift
    (E6b, 0.632) and moderate-shift (E6a, 0.751) values measured internally.
A prediction that survives contact with new data is worth considerably more
than the same number observed after the fact.

Reports, per run:
    accuracy / sensitivity / specificity at 0.5 and at the internally chosen tau
    AUROC
    failure-detection AUC (does entropy still identify errors?)
    coverage at which the retained set meets the WHO TPP, if ever

Usage
-----
    python -m scripts.external_eval --prepare                # download + resize once
    python -m scripts.external_eval --runs E3b_none_simam_s0 E3b_none_simam_s1 ...
    python -m scripts.external_eval --all-seeds E3b_none_simam
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from tb.train import build_model

KAGGLE_ID = "tawsifurrahman/tuberculosis-tb-chest-xray-dataset"
CACHE = "external_224"
TPP_SENS, TPP_SPEC = 0.90, 0.70


# ---------------------------------------------------------------- preparation
def prepare(out_root: str, max_per_class: int | None) -> None:
    """Download the cohort and write 224x224 grayscale PNGs, no CLAHE."""
    import kagglehub
    root = kagglehub.dataset_download(KAGGLE_ID)
    print(f"downloaded to {root}")

    # discover class folders wherever they live in the archive
    folders = {}
    for dirpath, dirnames, _ in os.walk(root):
        for d in dirnames:
            low = d.lower()
            if low.startswith("normal"):
                folders.setdefault(0, os.path.join(dirpath, d))
            elif low.startswith("tuberculosis") or low == "tb":
                folders.setdefault(1, os.path.join(dirpath, d))
    if len(folders) < 2:
        raise SystemExit(f"could not find Normal/Tuberculosis folders under {root}")

    os.makedirs(out_root, exist_ok=True)
    index = []
    for label, folder in sorted(folders.items()):
        files = sorted(glob.glob(os.path.join(folder, "*.png")) +
                       glob.glob(os.path.join(folder, "*.jpg")))
        if max_per_class:
            # deterministic subsample, keeps the run cheap and reproducible
            rng = np.random.default_rng(0)
            files = [files[i] for i in
                     sorted(rng.choice(len(files),
                                       min(max_per_class, len(files)),
                                       replace=False))]
        print(f"  label {label}: {len(files)} images from {os.path.basename(folder)}")
        for p in files:
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            name = f"{label}_{os.path.basename(p)}"
            name = os.path.splitext(name)[0] + ".png"
            cv2.imwrite(os.path.join(out_root, name),
                        cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA))
            index.append({"filename": name, "label": label})

    with open(os.path.join(out_root, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "label"])
        w.writeheader(); w.writerows(index)
    n1 = sum(r["label"] for r in index)
    print(f"\nprepared {len(index)} images ({len(index)-n1} normal / {n1} TB)"
          f" in {out_root}")
    print("NOTE: no CLAHE applied — this matches the E0/E3b 'none' branch.")


# ---------------------------------------------------------------- evaluation
def evaluate(run: str, results: str, ext_root: str, mc_n: int):
    import tensorflow as tf
    from tensorflow.keras.applications.vgg19 import preprocess_input
    from tb.phase3_infer import head_forward

    run_dir = os.path.join(results, run)
    cfg = json.load(open(os.path.join(run_dir, "metrics.json")))["config"]
    if cfg["variant"] != "none":
        print(f"  {run}: variant={cfg['variant']}; external images are "
              "unprocessed, so this comparison is not like-for-like. Skipping.")
        return None

    model, base = build_model(cfg)
    model.load_weights(os.path.join(run_dir, "best.weights.h5"))

    rows = list(csv.DictReader(open(os.path.join(ext_root, "index.csv"))))
    y = np.array([int(r["label"]) for r in rows])
    probs, ents = [], []

    for i in range(0, len(rows), 32):
        chunk = rows[i:i + 32]
        imgs = []
        for r in chunk:
            im = cv2.imread(os.path.join(ext_root, r["filename"]),
                            cv2.IMREAD_GRAYSCALE)
            imgs.append(np.stack([im] * 3, axis=-1))
        x = tf.convert_to_tensor(preprocess_input(np.asarray(imgs, np.float32)))
        f = base(x, training=False)
        mc = np.stack([np.asarray(head_forward(model, f, mc=True)).ravel()
                       for _ in range(mc_n)])
        m = mc.mean(axis=0)
        mp = np.clip(m, 1e-9, 1 - 1e-9)
        probs.append(m)
        ents.append(-(mp * np.log2(mp) + (1 - mp) * np.log2(1 - mp)))
        if i % 640 == 0:
            print(f"    {i}/{len(rows)}")

    p = np.concatenate(probs); e = np.concatenate(ents)
    np.save(os.path.join(run_dir, "external_probs.npy"),
            np.stack([y, p, e]))
    return y, p, e


def report(name, y, p, e, tau):
    def ss(t):
        yh = (p >= t).astype(int)
        tp = ((yh == 1) & (y == 1)).sum(); fn = ((yh == 0) & (y == 1)).sum()
        tn = ((yh == 0) & (y == 0)).sum(); fp = ((yh == 1) & (y == 0)).sum()
        return tp / max(tp + fn, 1), tn / max(tn + fp, 1)

    err = ((p >= 0.5).astype(int) != y).astype(int)
    det = roc_auc_score(err, e) if err.min() != err.max() else np.nan
    auc = roc_auc_score(y, p)
    s5, sp5 = ss(0.5); st, spt = ss(tau)

    # coverage curve driven by entropy
    order = np.argsort(e)
    hit = None
    for cov in np.linspace(1.0, 0.4, 40):
        idx = order[:max(int(cov * len(y)), 20)]
        yh = (p[idx] >= tau).astype(int)
        tp = ((yh == 1) & (y[idx] == 1)).sum(); fn = ((yh == 0) & (y[idx] == 1)).sum()
        tn = ((yh == 0) & (y[idx] == 0)).sum(); fp = ((yh == 1) & (y[idx] == 0)).sum()
        se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
        if se >= TPP_SENS and sp >= TPP_SPEC:
            hit = (cov, se, sp)
    print(f"\n{name}: n={len(y)}  error rate={err.mean()*100:.1f}%")
    print(f"  AUROC                {auc:.3f}")
    print(f"  sens/spec @0.5       {s5*100:.1f} / {sp5*100:.1f}")
    print(f"  sens/spec @tau={tau:.3f}  {st*100:.1f} / {spt*100:.1f}")
    print(f"  FAILURE-DETECTION AUC {det:.3f}   <- the pre-registered number")
    print(f"  TPP via abstention   " +
          (f"{hit[0]*100:.0f}% coverage ({hit[1]*100:.1f}/{hit[2]*100:.1f})"
           if hit else "never"))
    return det


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--ext-root", default=CACHE)
    ap.add_argument("--max-per-class", type=int, default=700)
    ap.add_argument("--results", default="results")
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--all-seeds", default=None)
    ap.add_argument("--tau", type=float, default=0.360,
                    help="operating threshold carried over from internal "
                         "validation (E3b default)")
    ap.add_argument("--mc", type=int, default=30)
    args = ap.parse_args()

    if args.prepare:
        prepare(args.ext_root, args.max_per_class)
        return

    runs = args.runs
    if args.all_seeds:
        runs = [f"{args.all_seeds}_s{s}" for s in (0, 1, 2)]
    if not runs:
        raise SystemExit("pass --runs or --all-seeds or --prepare")

    dets = []
    for r in runs:
        res = evaluate(r, args.results, args.ext_root, args.mc)
        if res is None:
            continue
        dets.append(report(r, *res, args.tau))

    if len(dets) > 1:
        d = np.array(dets)
        print(f"\n=== detection AUC across seeds: {d.mean():.3f} ± {d.std():.3f} ===")
        print("Prediction was 0.63-0.75. If it landed inside, the criterion "
              "transfers and you say so. If outside, report the miss — a failed "
              "pre-registered prediction is still a stronger result than an "
              "unregistered success.")


if __name__ == "__main__":
    main()
