"""
operating_point.py — what happens when you stop using argmax.

Every number in ablation_table.md is computed at a threshold of 0.5, which is
an arbitrary inheritance from the sigmoid, not a clinical decision. The WHO
Target Product Profile for a TB triage test asks for >=90% sensitivity and
>=70% specificity. This script asks, for each experiment:

  1. what threshold on the VALIDATION set achieves 90% sensitivity?
  2. applied to the test set, what specificity does that threshold buy?
  3. does the result meet the TPP?
  4. how badly calibrated are the probabilities (ECE, Brier)?

The threshold is always chosen on validation and applied to test. Choosing it
on test would leak test information into the decision.

No retraining — this reads results/*/predictions.csv.

Usage
-----
    python -m scripts.operating_point --results results --target-sens 0.90
"""

from __future__ import annotations

import argparse
import csv
import os
import re
from collections import defaultdict

import numpy as np

TPP_SENS = 0.90
TPP_SPEC = 0.70
B = 2000
RNG = np.random.default_rng(0)


def load(results: str):
    """experiment -> {split: (y, mean_prob over seeds)}"""
    per_exp = defaultdict(lambda: defaultdict(list))
    meta = {}
    for d in sorted(os.listdir(results)):
        p = os.path.join(results, d, "predictions.csv")
        if not os.path.exists(p):
            continue
        exp = re.sub(r"_s\d+$", "", d)
        rows = defaultdict(list)
        with open(p) as f:
            for r in csv.DictReader(f):
                rows[r["split"]].append((r["filename"], int(r["label"]),
                                         float(r["prob"])))
        for split, rs in rows.items():
            rs.sort()
            per_exp[exp][split].append(np.array([x[2] for x in rs]))
            meta.setdefault((exp, split),
                            np.array([x[1] for x in rs]))
    out = {}
    for exp, splits in per_exp.items():
        out[exp] = {s: (meta[(exp, s)], np.mean(ps, axis=0))
                    for s, ps in splits.items() if len(ps)}
    return out


def sens_spec(y, p, thr):
    yh = (p >= thr).astype(int)
    tp = ((yh == 1) & (y == 1)).sum(); fn = ((yh == 0) & (y == 1)).sum()
    tn = ((yh == 0) & (y == 0)).sum(); fp = ((yh == 1) & (y == 0)).sum()
    return (tp / max(tp + fn, 1), tn / max(tn + fp, 1))


def threshold_for_sens(y, p, target):
    """Highest threshold on this set that still reaches `target` sensitivity."""
    best = 0.0
    for thr in np.unique(np.concatenate([p, [0.0, 1.0]])):
        s, _ = sens_spec(y, p, thr)
        if s >= target:
            best = max(best, float(thr))
    return best


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() == 0:
            continue
        total += (m.sum() / len(p)) * abs(y[m].mean() - p[m].mean())
    return float(total)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--target-sens", type=float, default=TPP_SENS)
    ap.add_argument("--out", default="results/tables/operating_points.md")
    args = ap.parse_args()

    data = load(args.results)
    lines = ["# Operating point analysis", "",
             f"Threshold chosen on validation for >= {args.target_sens:.0%} "
             f"sensitivity, then applied unchanged to test.",
             f"WHO TPP for TB triage: sensitivity >= {TPP_SENS:.0%}, "
             f"specificity >= {TPP_SPEC:.0%}.", "",
             "| Experiment | argmax sens/spec | tau | test sens/spec @tau | "
             "meets TPP | ECE | Brier |", "|---|---|---|---|---|---|---|"]

    for exp in sorted(data):
        d = data[exp]
        if "val" not in d or "test" not in d:
            continue
        yv, pv = d["val"]
        yt, pt = d["test"]

        s05, sp05 = sens_spec(yt, pt, 0.5)
        tau = threshold_for_sens(yv, pv, args.target_sens)
        s, sp = sens_spec(yt, pt, tau)
        meets = "yes" if (s >= TPP_SENS and sp >= TPP_SPEC) else "no"

        # bootstrap the test set at the fixed validation-chosen threshold
        ss, sps = [], []
        for _ in range(B):
            idx = RNG.integers(0, len(yt), len(yt))
            if len(set(yt[idx].tolist())) < 2:
                continue
            a, b = sens_spec(yt[idx], pt[idx], tau)
            ss.append(a); sps.append(b)
        slo, shi = np.percentile(ss, [2.5, 97.5])
        splo, sphi = np.percentile(sps, [2.5, 97.5])

        e = ece(yt, pt)
        brier = float(np.mean((pt - yt) ** 2))

        print(f"{exp:<18} argmax {s05*100:5.1f}/{sp05*100:5.1f}   "
              f"tau={tau:.3f}  ->  {s*100:5.1f} [{slo*100:.1f}-{shi*100:.1f}] / "
              f"{sp*100:5.1f} [{splo*100:.1f}-{sphi*100:.1f}]  "
              f"TPP:{meets}  ECE={e:.3f}")
        lines.append(
            f"| {exp} | {s05*100:.1f} / {sp05*100:.1f} | {tau:.3f} | "
            f"{s*100:.1f} [{slo*100:.1f}–{shi*100:.1f}] / "
            f"{sp*100:.1f} [{splo*100:.1f}–{sphi*100:.1f}] | "
            f"**{meets}** | {e:.3f} | {brier:.3f} |")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")
    print("\nRead the gap between the argmax column and the tau column. That gap "
          "is what threshold selection buys, and it costs no retraining.\n"
          "Where a validation-chosen threshold fails to transfer to test, you "
          "have direct evidence that a fixed operating point is unsafe across "
          "acquisition sources — which is the case for abstention.")


if __name__ == "__main__":
    main()
