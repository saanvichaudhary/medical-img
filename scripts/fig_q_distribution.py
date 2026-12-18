"""
fig_q_distribution.py — paper Figure 2, straight from adaptive_decision_log.csv.

Panel A: distribution of Q across the dataset, with the skip and max thresholds
         marked. Shows the thresholds sit inside the data, not on arbitrary values.
Panel B: Q -> clip limit transfer function with the actual images scattered on it.
Panel C: Q per hospital. If the two distributions separate, that single panel is
         the argument against a global clip limit.

Usage
-----
    python -m scripts.fig_q_distribution --variants-root variants --out figures/fig2_q.png
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants-root", default="variants")
    ap.add_argument("--out", default="figures/fig2_q.png")
    args = ap.parse_args()

    df = pd.read_csv(os.path.join(args.variants_root, "adaptive_decision_log.csv"))
    with open(os.path.join(args.variants_root, "clahe_thresholds.json")) as f:
        p = json.load(f)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))

    ax[0].hist(df["Q"], bins=40, color="#4a6fa5", edgecolor="white", linewidth=0.4)
    ax[0].axvline(p["skip_threshold"], color="#c1442e", ls="--", lw=1.4,
                  label=f"skip (p25) = {p['skip_threshold']:.3f}")
    ax[0].axvline(p["max_threshold"], color="#1f7a4d", ls="--", lw=1.4,
                  label=f"max (p90) = {p['max_threshold']:.3f}")
    ax[0].set_xlabel("enhancement-need score $Q$")
    ax[0].set_ylabel("images")
    ax[0].set_title("(a) $Q$ distribution")
    ax[0].legend(fontsize=7, frameon=False)

    q = np.linspace(0, 1, 400)
    curve = np.where(
        q <= p["skip_threshold"], 0.0,
        np.where(q >= p["max_threshold"], p["clip_max"],
                 p["clip_min"] + (q - p["skip_threshold"])
                 / max(p["max_threshold"] - p["skip_threshold"], 1e-8)
                 * (p["clip_max"] - p["clip_min"])))
    ax[1].plot(q, curve, color="#333", lw=1.8, zorder=3)
    ax[1].scatter(df["Q"], df["clip_limit"], s=5, alpha=0.25, color="#4a6fa5", zorder=2)
    ax[1].axhline(2.0, color="#c1442e", ls=":", lw=1.2,
                  label="fixed CLAHE (clip = 2.0)")
    ax[1].set_xlabel("$Q$")
    ax[1].set_ylabel("CLAHE clip limit")
    ax[1].set_title("(b) transfer function")
    ax[1].legend(fontsize=7, frameon=False)

    for src, c in (("montgomery", "#c1442e"), ("shenzhen", "#4a6fa5")):
        sub = df[df["source"] == src]
        if len(sub):
            ax[2].hist(sub["Q"], bins=30, alpha=0.55, color=c, density=True,
                       label=f"{src} (n={len(sub)}, mean={sub['Q'].mean():.3f})")
    ax[2].set_xlabel("$Q$")
    ax[2].set_ylabel("density")
    ax[2].set_title("(c) $Q$ by acquisition source")
    ax[2].legend(fontsize=7, frameon=False)

    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(args.out, dpi=300)
    print(f"wrote {args.out}")

    skipped = (df["clip_limit"] == 0).mean() * 100
    print(f"\nSentence you can put in the Results section:")
    print(f'  "Adaptive selection skipped enhancement entirely for {skipped:.1f}% of '
          f'images and applied clip limits spanning [{df["clip_limit"][df["clip_limit"]>0].min():.2f}, '
          f'{df["clip_limit"].max():.2f}], whereas the field-default protocol applies '
          f'a clip limit of 2.0 to all images."')


if __name__ == "__main__":
    main()
