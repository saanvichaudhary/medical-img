"""
selective_agg.py — aggregate the coverage analysis across seeds.

selective.py reports one run. The seeds disagree substantially (coverage at
which TPP is first met ranged 52-82% for the same configuration), so a single
run is not reportable. This aggregates every seed of every experiment and
reports mean +/- sd per gate, plus how many seeds reach the WHO TPP at all.

The `random` gate is the null. A gate that does not beat it carries no
information about correctness, however intuitive it seems.

Usage
-----
    python -m scripts.selective_agg --results results --out results/tables/selective_summary.md
"""

from __future__ import annotations

import argparse
import os
import re
from collections import defaultdict

import numpy as np

from tb.selective import (arrays, aurc, curve, first_tpp, read, tau_for_sens)

GATES = ("random", "uncertainty", "anatomy", "both")


def analyse(path: str, target: float, seed: int):
    rows = read(path)
    yv, pv, _, _, _ = arrays(rows, "val")
    tau = tau_for_sens(yv, pv, target)
    yt, pt, ent, lf, _ = arrays(rows, "test")

    def norm(v):
        ok = np.isfinite(v)
        out = np.full_like(v, 0.5, dtype=float)
        if ok.sum() > 1:
            lo, hi = np.nanpercentile(v[ok], [2, 98])
            out[ok] = np.clip((v[ok] - lo) / max(hi - lo, 1e-9), 0, 1)
        return out

    ru, ra = norm(ent), 1.0 - norm(lf)
    ra[~np.isfinite(lf)] = 0.5
    g = {"random": np.random.default_rng(seed).random(len(yt)),
         "uncertainty": ru, "anatomy": ra, "both": 0.5 * ru + 0.5 * ra}

    out = {}
    for name, score in g.items():
        pts = curve(yt, pt, score, tau)
        hit = first_tpp(pts)
        out[name] = (aurc(pts), hit[0] if hit else np.nan)
    return out, tau


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--target-sens", type=float, default=0.90)
    ap.add_argument("--out", default="results/tables/selective_summary.md")
    args = ap.parse_args()

    per_exp = defaultdict(lambda: defaultdict(list))
    taus = defaultdict(list)
    for d in sorted(os.listdir(args.results)):
        p = os.path.join(args.results, d, "phase3.csv")
        if not os.path.exists(p):
            continue
        exp = re.sub(r"_s\d+$", "", d)
        seed = int(re.search(r"_s(\d+)$", d).group(1))
        res, tau = analyse(p, args.target_sens, seed)
        taus[exp].append(tau)
        for gate, (a, cov) in res.items():
            per_exp[exp][gate].append((a, cov))

    lines = ["# Selective prediction, aggregated over seeds", "",
             f"Threshold chosen on validation for {args.target_sens:.0%} "
             "sensitivity. AURC: area under the risk-coverage curve, "
             "lower is better. `random` is the null gate.", "",
             "| Experiment | gate | AURC (mean ± sd) | seeds meeting TPP | "
             "coverage at TPP |", "|---|---|---|---|---|"]

    for exp in sorted(per_exp):
        print(f"\n=== {exp} (tau {np.mean(taus[exp]):.3f} ± "
              f"{np.std(taus[exp]):.3f}) ===")
        for gate in GATES:
            vals = per_exp[exp].get(gate)
            if not vals:
                continue
            a = np.array([v[0] for v in vals])
            cov = np.array([v[1] for v in vals], dtype=float)
            n_hit = int(np.isfinite(cov).sum())
            cov_s = (f"{np.nanmean(cov)*100:.0f}%" if n_hit else "—")
            beats = "" if gate == "random" else (
                "  *" if a.mean() < np.array(
                    [v[0] for v in per_exp[exp]["random"]]).mean() - 0.02 else "")
            print(f"  {gate:<12} AURC {a.mean():.4f} ± {a.std():.4f}   "
                  f"TPP {n_hit}/{len(vals)} seeds  cov {cov_s}{beats}")
            lines.append(f"| {exp} | {gate} | {a.mean():.4f} ± {a.std():.4f} | "
                         f"{n_hit}/{len(vals)} | {cov_s} |")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")
    print("\nA gate whose AURC is not clearly below `random` carries no "
          "information about correctness. Report that as an equivalence, "
          "not as a weak positive.")


if __name__ == "__main__":
    main()
