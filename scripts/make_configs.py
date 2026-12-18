"""
make_configs.py — write every config in the ablation table. Run once.

Experiment grid (Phase 2 of the roadmap), 3 seeds each = 21 runs:

    E0  none      no CLAHE                   new reference baseline
    E1  fixed     clipLimit=2.0, 8x8         the literature default
    E2  adaptive  per-image clip limit       Contribution #1
    E3  adaptive  + SimAM                    Contribution #2
    E3b none      + SimAM                    SimAM without CLAHE
    E6a shenzhen -> montgomery               external validation
    E6b montgomery -> shenzhen               external validation (reverse)

E4 (MC dropout) and E5 (temperature scaling) are inference-time only — they
reuse E3's trained weights and need no extra training runs.

On Colab free tier budget roughly 8-12 min per run. Do not start all 21 in one
session; run one experiment (3 seeds) per sitting and let results/ accumulate.
"""

import json
import os

SEEDS = (0, 1, 2)
OUT = "configs"

GRID = {
    "E0_none":     dict(variant="none",     use_simam=False),
    "E1_fixed":    dict(variant="fixed",    use_simam=False),
    "E2_adaptive": dict(variant="adaptive", use_simam=False),
    "E3_simam":    dict(variant="adaptive", use_simam=True),
    "E3b_none_simam": dict(variant="none",  use_simam=True),
    "E6a_shen2mont": dict(variant="none", use_simam=True,
                          train_sources=["shenzhen"], test_sources=["montgomery"]),
    "E6b_mont2shen": dict(variant="none", use_simam=True,
                          train_sources=["montgomery"], test_sources=["shenzhen"]),
}


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    written = []
    for exp, body in GRID.items():
        for s in SEEDS:
            name = f"{exp}_s{s}"
            cfg = dict(name=name, seed=s, **body)
            path = os.path.join(OUT, f"{name}.json")
            with open(path, "w") as f:
                json.dump(cfg, f, indent=2)
            written.append(path)

    print(f"wrote {len(written)} configs to {OUT}/")
    print("\nrun them with:")
    print("  for c in configs/E0_none_s*.json; do python -m tb.train --config $c; done")
    print("\nnote: E6b trains on 138 Montgomery images only. Expect it to be weak — "
          "that weakness is a result, not a bug, and it is exactly what motivates "
          "abstention.")


if __name__ == "__main__":
    main()
