"""
selective.py — the accuracy-vs-coverage curve. This is the paper's headline.

Given phase3.csv, the system may abstain. Two gates:

    uncertainty   abstain when MC-dropout predictive entropy is high
    anatomy       abstain when Grad-CAM energy inside the lungs is low

Everything is tuned on VALIDATION and evaluated on TEST. The operating
threshold tau is also chosen on validation (for the target sensitivity), so no
test information touches any decision.

Reports, for each gate:
  - coverage / sensitivity / specificity across the sweep
  - AURC (area under the risk-coverage curve; lower is better)
  - the coverage at which the retained set first meets the WHO TPP
    (>=90% sensitivity, >=70% specificity)

The gate ablation is the honest part: if anatomy adds nothing over uncertainty
alone, that is a finding and you report it. Check it separately in-distribution
and cross-source — anatomy gating should earn its keep under domain shift.

Usage
-----
    python -m tb.selective --run E3b_none_simam_s0 --target-sens 0.90
"""

from __future__ import annotations

import argparse
import csv
import os

import numpy as np

TPP_SENS, TPP_SPEC = 0.90, 0.70


def read(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(dict(
                split=r["split"], source=r["source"], label=int(r["label"]),
                prob=float(r["prob"]), mc_mean=float(r["mc_mean"]),
                entropy=float(r["entropy"]),
                lung_frac=float(r["lung_frac"]) if r["lung_frac"] else np.nan))
    return rows


def arrays(rows, split=None):
    if split:
        rows = [r for r in rows if r["split"] == split]
    return (np.array([r["label"] for r in rows]),
            np.array([r["mc_mean"] for r in rows]),
            np.array([r["entropy"] for r in rows]),
            np.array([r["lung_frac"] for r in rows]),
            np.array([r["source"] for r in rows]))


def sens_spec(y, p, tau):
    yh = (p >= tau).astype(int)
    tp = ((yh == 1) & (y == 1)).sum(); fn = ((yh == 0) & (y == 1)).sum()
    tn = ((yh == 0) & (y == 0)).sum(); fp = ((yh == 1) & (y == 0)).sum()
    return tp / max(tp + fn, 1), tn / max(tn + fp, 1)


def tau_for_sens(y, p, target):
    best = 0.0
    for t in np.unique(np.concatenate([p, [0.0, 1.0]])):
        if sens_spec(y, p, t)[0] >= target:
            best = max(best, float(t))
    return best


def curve(y, p, score, tau, n=40):
    """score: higher = more likely to be REJECTED. Sweep coverage 100%->40%."""
    order = np.argsort(score)               # keep the lowest-score images
    out = []
    for cov in np.linspace(1.0, 0.4, n):
        k = max(int(round(cov * len(y))), 20)
        idx = order[:k]
        if len(set(y[idx].tolist())) < 2:
            continue
        se, sp = sens_spec(y[idx], p[idx], tau)
        acc = float(((p[idx] >= tau).astype(int) == y[idx]).mean())
        out.append((k / len(y), acc, se, sp))
    return out


def aurc(pts):
    """Area under risk (1-accuracy) vs coverage. Lower is better."""
    if len(pts) < 2:
        return np.nan
    c = np.array([p[0] for p in pts]); r = 1 - np.array([p[1] for p in pts])
    o = np.argsort(c)
    return float(np.trapezoid(r[o], c[o]) / (c.max() - c.min()))


def first_tpp(pts):
    for cov, acc, se, sp in pts:              # descending coverage
        if se >= TPP_SENS and sp >= TPP_SPEC:
            return cov, se, sp
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--run", required=True)
    ap.add_argument("--target-sens", type=float, default=TPP_SENS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    path = os.path.join(args.results, args.run, "phase3.csv")
    rows = read(path)

    yv, pv, _, _, _ = arrays(rows, "val")
    tau = tau_for_sens(yv, pv, args.target_sens)
    yt, pt, ent, lf, src = arrays(rows, "test")
    print(f"{args.run}: tau={tau:.3f} (validation, {args.target_sens:.0%} sens), "
          f"n_test={len(yt)}")

    # normalise both signals to [0,1] so "both" is a fair combination
    def norm(v):
        ok = np.isfinite(v)
        out = np.full_like(v, 0.5, dtype=float)
        if ok.sum() > 1:
            lo, hi = np.nanpercentile(v[ok], [2, 98])
            out[ok] = np.clip((v[ok] - lo) / max(hi - lo, 1e-9), 0, 1)
        return out

    reject_unc = norm(ent)                     # high entropy -> reject
    reject_ana = 1.0 - norm(lf)                # low lung fraction -> reject
    # images with no mask cannot be anatomy-gated; leave them neutral
    reject_ana[~np.isfinite(lf)] = 0.5
    rng_gate = np.random.default_rng(0).random(len(yt))
    gates = {"random": rng_gate,
             "uncertainty": reject_unc,
             "anatomy": reject_ana,
             "both": 0.5 * reject_unc + 0.5 * reject_ana}

    lines = [f"# Selective prediction — {args.run}", "",
             f"tau = {tau:.3f} chosen on validation for "
             f"{args.target_sens:.0%} sensitivity. n_test = {len(yt)}.", "",
             "| gate | AURC | full-coverage sens/spec | TPP first met at |",
             "|---|---|---|---|"]

    base = curve(yt, pt, np.zeros_like(pt), tau, n=1)
    se0, sp0 = base[0][2], base[0][3]

    for name, score in gates.items():
        pts = curve(yt, pt, score, tau)
        a = aurc(pts)
        hit = first_tpp(pts)
        hit_s = (f"{hit[0]*100:.0f}% coverage ({hit[1]*100:.1f}/{hit[2]*100:.1f})"
                 if hit else "never")
        print(f"  {name:<12} AURC={a:.4f}  TPP: {hit_s}")
        lines.append(f"| {name} | {a:.4f} | {se0*100:.1f} / {sp0*100:.1f} | {hit_s} |")

        if name == "both":
            lines += ["", "## Coverage sweep (both gates)", "",
                      "| coverage | accuracy | sensitivity | specificity |",
                      "|---|---|---|---|"]
            for cov, acc, se, sp in pts[::4]:
                lines.append(f"| {cov*100:.0f}% | {acc*100:.1f} | "
                             f"{se*100:.1f} | {sp*100:.1f} |")

    for s in ("montgomery", "shenzhen"):
        m = src == s
        if m.sum() < 30 or len(set(yt[m].tolist())) < 2:
            continue
        print(f"  [{s}] n={m.sum()}")
        for name, score in gates.items():
            pts = curve(yt[m], pt[m], score[m], tau)
            print(f"     {name:<12} AURC={aurc(pts):.4f}")

    out = args.out or os.path.join(args.results, args.run, "selective.md")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {out}")
    print("If 'anatomy' does not beat 'uncertainty', say so plainly. The "
          "interesting comparison is under domain shift, not in-distribution.")


if __name__ == "__main__":
    main()
