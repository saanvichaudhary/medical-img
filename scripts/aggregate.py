"""
aggregate.py — turn results/ into the ablation table, with confidence intervals.

The test set is ~120 images. One image is 0.83%. A single-seed point estimate
is not evidence of anything, and a reviewer will say so. This script:

  1. groups runs by experiment (E2_adaptive_s0/s1/s2 -> E2_adaptive)
  2. bootstraps the test set (B resamples of the image indices)
  3. for each resample, computes the metric per seed and averages across seeds
  4. reports mean and a percentile 95% CI

So the interval covers both sampling noise and seed noise. If two rows' CIs
overlap heavily, say so in the paper rather than bolding the larger number.

Usage
-----
    python -m scripts.aggregate --results results --out results/tables/ablation_table.md
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score

B = 2000
RNG = np.random.default_rng(0)
METRICS = ("accuracy", "precision", "recall", "specificity", "f1", "auroc")


def load_run(run_dir: str):
    p = os.path.join(run_dir, "predictions.csv")
    if not os.path.exists(p):
        return None
    rows = []
    with open(p) as f:
        for r in csv.DictReader(f):
            if r["split"] == "test":
                rows.append((r["filename"], int(r["label"]), float(r["prob"])))
    rows.sort()
    if not rows:
        return None
    names = [r[0] for r in rows]
    y = np.array([r[1] for r in rows])
    p_ = np.array([r[2] for r in rows])
    return names, y, p_


def compute(y, p, thr=0.5) -> dict:
    yhat = (p >= thr).astype(int)
    tp = ((yhat == 1) & (y == 1)).sum()
    tn = ((yhat == 0) & (y == 0)).sum()
    fp = ((yhat == 1) & (y == 0)).sum()
    fn = ((yhat == 0) & (y == 1)).sum()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auroc = roc_auc_score(y, p) if len(set(y.tolist())) > 1 else np.nan
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec,
                specificity=spec, f1=f1, auroc=auroc)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables/ablation_table.md")
    args = ap.parse_args()

    groups = defaultdict(list)
    for d in sorted(os.listdir(args.results)):
        full = os.path.join(args.results, d)
        if not os.path.isdir(full):
            continue
        loaded = load_run(full)
        if loaded is None:
            print(f"  skipping {d} (no predictions.csv)")
            continue
        exp = re.sub(r"_s\d+$", "", d)
        groups[exp].append((d, loaded))

    if not groups:
        raise SystemExit("no runs found — train something first")

    lines = ["| Experiment | Seeds | Accuracy | Precision | Recall | Specificity | F1 | AUROC |",
             "|---|---|---|---|---|---|---|---|"]

    for exp in sorted(groups):
        runs = groups[exp]
        names0 = runs[0][1][0]
        aligned = []
        for run_name, (names, y, p) in runs:
            if names != names0:
                print(f"  !! {run_name} has a different test set — excluded. "
                      "Did you re-split between runs?")
                continue
            aligned.append((y, p))
        if not aligned:
            continue

        y0 = aligned[0][0]
        n = len(y0)

        point = {m: np.mean([compute(y, p)[m] for y, p in aligned]) for m in METRICS}

        boot = {m: [] for m in METRICS}
        for _ in range(B):
            idx = RNG.integers(0, n, n)
            if len(set(y0[idx].tolist())) < 2:
                continue
            per_seed = [compute(y[idx], p[idx]) for y, p in aligned]
            for m in METRICS:
                boot[m].append(np.mean([d[m] for d in per_seed]))

        cells = []
        for m in METRICS:
            lo, hi = np.percentile(boot[m], [2.5, 97.5])
            scale = 1.0 if m == "auroc" else 100.0
            fmt = "{:.3f}" if m == "auroc" else "{:.1f}"
            cells.append(f"{fmt.format(point[m]*scale)} "
                         f"[{fmt.format(lo*scale)}–{fmt.format(hi*scale)}]")

        lines.append(f"| {exp} | {len(aligned)} | " + " | ".join(cells) + " |")
        print(f"{exp:<18} n_test={n}  acc={point['accuracy']*100:.2f}  "
              f"f1={point['f1']*100:.2f}  auroc={point['auroc']:.3f}")

    table = "\n".join(lines)
    header = (f"# Ablation table\n\nTest set n = {n} images. "
              f"Mean over seeds; 95% percentile bootstrap CI ({B} resamples) "
              "covering both image sampling and seed variation.\n\n")
    with open(args.out, "w") as f:
        f.write(header + table + "\n")

    print("\n" + table)
    print(f"\nwrote {args.out}")
    print("\nRead the CIs before you write any sentence containing the word "
          '"improves". If they overlap, the honest claim is "comparable".')


if __name__ == "__main__":
    main()
