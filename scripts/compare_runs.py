"""
compare_runs.py — paired comparison between experiments.

aggregate.py gives each experiment its own marginal CI. Those overlap easily
and answer the wrong question. Every experiment here was evaluated on the SAME
120 images with the SAME three seeds, so the comparisons are paired: the right
statistic is a confidence interval on the DIFFERENCE, computed by resampling
images and recomputing both sides on the same resample.

Also reports McNemar's test on the discordant pairs — of the images where two
configurations disagree, how lopsided is the disagreement? That is the sharpest
available test on 120 images.

Each experiment is represented by the mean predicted probability across its
seeds (a 3-model ensemble), which removes seed noise from the comparison.

Usage
-----
    python -m scripts.compare_runs --results results --baseline E0_none \
        --others E1_fixed E2_adaptive E3_simam
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

B = 4000
RNG = np.random.default_rng(0)


def load_experiment(results: str, exp: str):
    """Mean probability across seeds, aligned by filename."""
    per_seed, meta = [], None
    for d in sorted(os.listdir(results)):
        if re.sub(r"_s\d+$", "", d) != exp:
            continue
        p = os.path.join(results, d, "predictions.csv")
        if not os.path.exists(p):
            continue
        rows = []
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["split"] == "test":
                    rows.append((r["filename"], r["source"], int(r["label"]),
                                 float(r["prob"])))
        rows.sort()
        if meta is None:
            meta = [(a, b, c) for a, b, c, _ in rows]
        elif [(a, b, c) for a, b, c, _ in rows] != meta:
            raise SystemExit(f"{d}: test set does not match — was the split changed?")
        per_seed.append(np.array([x[3] for x in rows]))

    if not per_seed:
        raise SystemExit(f"no runs found for {exp}")
    names = [m[0] for m in meta]
    sources = np.array([m[1] for m in meta])
    y = np.array([m[2] for m in meta])
    return names, sources, y, np.mean(per_seed, axis=0), len(per_seed)


def acc(y, p):
    return float(((p >= 0.5).astype(int) == y).mean())


def f1(y, p):
    yh = (p >= 0.5).astype(int)
    tp = ((yh == 1) & (y == 1)).sum()
    fp = ((yh == 1) & (y == 0)).sum()
    fn = ((yh == 0) & (y == 1)).sum()
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return float(2 * pr * rc / (pr + rc)) if pr + rc else 0.0


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y.tolist())) > 1 else np.nan


METRICS = {"accuracy": acc, "F1": f1, "AUROC": auc}


def paired_delta(y, pa, pb):
    """CI on (B - A) by resampling images once and scoring both sides on it."""
    out = {}
    n = len(y)
    for name, fn in METRICS.items():
        point = fn(y, pb) - fn(y, pa)
        draws = []
        for _ in range(B):
            idx = RNG.integers(0, n, n)
            if len(set(y[idx].tolist())) < 2:
                continue
            draws.append(fn(y[idx], pb[idx]) - fn(y[idx], pa[idx]))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        # two-sided bootstrap p-value: how often the difference flips sign
        draws = np.asarray(draws)
        pval = 2 * min((draws <= 0).mean(), (draws >= 0).mean())
        out[name] = (point, lo, hi, min(pval, 1.0))
    return out


def mcnemar(y, pa, pb):
    a = (pa >= 0.5).astype(int) == y
    b = (pb >= 0.5).astype(int) == y
    b_only = int((~a & b).sum())      # B fixes what A got wrong
    a_only = int((a & ~b).sum())      # B breaks what A got right
    n = a_only + b_only
    p = binomtest(b_only, n, 0.5).pvalue if n else 1.0
    return a_only, b_only, n, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--others", nargs="+", required=True)
    ap.add_argument("--out", default="results/tables/paired_comparison.md")
    args = ap.parse_args()

    names, sources, y, p_base, k = load_experiment(args.results, args.baseline)
    print(f"baseline {args.baseline}: {k} seeds, n_test={len(y)}\n")

    lines = [f"# Paired comparison against `{args.baseline}`", "",
             f"n = {len(y)} test images, seeds ensembled, "
             f"{B} paired bootstrap resamples.", "",
             "| vs | metric | delta | 95% CI | p |", "|---|---|---|---|---|"]

    for exp in args.others:
        _, _, y2, p_exp, k2 = load_experiment(args.results, exp)
        assert (y2 == y).all()
        d = paired_delta(y, p_base, p_exp)

        print(f"--- {exp} vs {args.baseline} ---")
        for m, (pt, lo, hi, pv) in d.items():
            sig = "  *" if lo > 0 or hi < 0 else ""
            scale = 1 if m == "AUROC" else 100
            print(f"  {m:<9} {pt*scale:+.3f}  CI [{lo*scale:+.3f}, {hi*scale:+.3f}]  "
                  f"p={pv:.3f}{sig}")
            lines.append(f"| {exp} | {m} | {pt*scale:+.3f} | "
                         f"[{lo*scale:+.3f}, {hi*scale:+.3f}] | {pv:.3f} |")

        a_only, b_only, n_disc, pv = mcnemar(y, p_base, p_exp)
        print(f"  McNemar: {exp} fixes {b_only}, breaks {a_only} "
              f"({n_disc} discordant), p={pv:.3f}")
        lines.append(f"| {exp} | McNemar | fixes {b_only} / breaks {a_only} | "
                     f"{n_disc} discordant | {pv:.3f} |")

        for src in ("montgomery", "shenzhen"):
            m = sources == src
            if m.sum() < 15 or len(set(y[m].tolist())) < 2:
                continue
            print(f"    {src:<11} n={m.sum():<4} "
                  f"acc {acc(y[m], p_base[m])*100:.1f} -> {acc(y[m], p_exp[m])*100:.1f}"
                  f"   AUROC {auc(y[m], p_base[m]):.3f} -> {auc(y[m], p_exp[m]):.3f}")
        print()

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}")
    print("\nA CI on the difference that excludes zero is a real effect. "
          "One that spans zero means the two configurations are not "
          "distinguishable on this test set — say exactly that.")


if __name__ == "__main__":
    main()
