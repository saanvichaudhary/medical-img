"""
run_phase1.py — one command per stage.

    !python -m scripts.run_phase1 prep                 # dataset -> split -> variants -> figure -> configs
    !python -m scripts.run_phase1 train E0_none        # 3 seeds of one experiment
    !python -m scripts.run_phase1 train all            # every experiment (long — use one at a time)
    !python -m scripts.run_phase1 table                # rebuild ablation_table.md
    !python -m scripts.run_phase1 status               # what's done, what's left

Options:
    --data-root PATH   skip the kagglehub download and use an existing folder
    --force            redo a stage that has already completed

Stages are idempotent: `prep` skips work that is already on disk, so re-running
after a runtime disconnect costs seconds, not a rebuild.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIGS = os.path.join(ROOT, "configs")
MANIFEST = os.path.join(CONFIGS, "split_manifest.json")
VARIANTS = os.path.join(ROOT, "variants")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
TABLE = os.path.join(RESULTS, "tables", "ablation_table.md")

EXPERIMENTS = ["E0_none", "E1_fixed", "E2_adaptive", "E3_simam", "E3b_none_simam",
               "E6a_shen2mont", "E6b_mont2shen"]


def sh(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit(f"\nFAILED: {' '.join(cmd)}")


def get_data_root(override: str | None) -> str:
    if override:
        return override
    cache = os.path.join(ROOT, ".data_root")
    if os.path.exists(cache):
        p = open(cache).read().strip()
        if os.path.isdir(p):
            print(f"[prep] reusing dataset at {p}")
            return p
    print("[prep] downloading dataset from Kaggle ...")
    import kagglehub
    p = kagglehub.dataset_download("nikhilpandey360/chest-xray-masks-and-labels")
    open(cache, "w").write(p)
    print(f"[prep] dataset at {p}")
    return p


def local_variants() -> str:
    """
    Training reads ~560 images per epoch. Google Drive's FUSE mount is slow on
    many small files, so mirror the processed images onto local disk once per
    session. They are ~70 MB and fully regenerable, so losing them on a runtime
    reset costs nothing.
    """
    if "/drive/" not in VARIANTS or not os.path.isdir(VARIANTS):
        return VARIANTS
    local = "/content/tb_variants"
    if not os.path.isdir(local):
        print("[train] mirroring variants to local disk (Drive is slow per-file) ...")
        shutil.copytree(VARIANTS, local)
        print(f"[train] cached at {local}")
    return local


def cmd_prep(args) -> None:
    data_root = get_data_root(args.data_root)

    if os.path.exists(MANIFEST) and not args.force:
        print(f"[prep] {os.path.basename(MANIFEST)} exists — skipping split. "
              "Use --force ONLY if you are prepared to discard results/.")
    else:
        if os.path.isdir(RESULTS) and os.listdir(RESULTS):
            raise SystemExit(
                "results/ is not empty. Re-splitting now would make existing runs\n"
                "incomparable with new ones. Delete results/ deliberately first."
            )
        sh([sys.executable, "-m", "scripts.setup_data", "--data-root", data_root,
            "--out", MANIFEST])

    if os.path.exists(os.path.join(VARIANTS, "clahe_thresholds.json")) and not args.force:
        print("[prep] variants/ already built — skipping.")
    else:
        sh([sys.executable, "-m", "scripts.build_variants", "--manifest", MANIFEST,
            "--out-root", VARIANTS, "--data-root", data_root])

    sh([sys.executable, "-m", "scripts.fig_q_distribution", "--variants-root", VARIANTS,
        "--out", os.path.join(FIGURES, "fig2_q.png")])
    sh([sys.executable, "-m", "scripts.make_configs"])

    print("\n" + "=" * 60)
    print("PREP COMPLETE. Switch runtime to GPU (Runtime > Change runtime")
    print("type > T4), then:   !python -m scripts.run_phase1 train E0_none")
    print("=" * 60)


def cmd_train(args) -> None:
    if not os.path.exists(MANIFEST):
        raise SystemExit("no split_manifest.json — run `prep` first.")

    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        print(f"[train] TensorFlow {tf.__version__}, GPUs: {len(gpus)}")
        if not gpus:
            print("[train] !! NO GPU. Runtime > Change runtime type > T4, "
                  "or each run takes hours instead of minutes.")
            if not args.force:
                raise SystemExit("refusing to start on CPU. Pass --force to override.")
    except ImportError:
        raise SystemExit("tensorflow not importable — are you in Colab?")

    targets = EXPERIMENTS if args.experiment == "all" else [args.experiment]
    bad = [t for t in targets if t not in EXPERIMENTS]
    if bad:
        raise SystemExit(f"unknown experiment {bad}. Choose from: {EXPERIMENTS} or 'all'")

    todo = []
    for exp in targets:
        for s in (0, 1, 2):
            name = f"{exp}_s{s}"
            cfg = os.path.join(CONFIGS, f"{name}.json")
            done = os.path.exists(os.path.join(RESULTS, name, "metrics.json"))
            if done and not args.force:
                print(f"[train] {name} already done — skipping.")
                continue
            todo.append((name, cfg))

    if not todo:
        print("[train] nothing to do.")
        return

    print(f"[train] {len(todo)} run(s) queued: {[n for n, _ in todo]}")
    vroot = local_variants()
    t0 = time.time()
    for i, (name, cfg) in enumerate(todo, 1):
        print(f"\n########## [{i}/{len(todo)}] {name} ##########")
        sh([sys.executable, "-m", "tb.train", "--config", cfg,
            "--manifest", MANIFEST, "--variants-root", vroot,
            "--results-root", RESULTS])
        el = time.time() - t0
        print(f"[train] elapsed {el/60:.1f} min, ~{el/i/60:.1f} min per run")

    cmd_table(args)


def cmd_table(args) -> None:
    if not os.path.isdir(RESULTS) or not os.listdir(RESULTS):
        print("[table] no results yet.")
        return
    sh([sys.executable, "-m", "scripts.aggregate", "--results", RESULTS,
        "--out", TABLE])


def cmd_status(args) -> None:
    def tick(ok: bool) -> str:
        return "[x]" if ok else "[ ]"

    print(f"folder: {ROOT}\n")
    print(f"{tick(os.path.exists(MANIFEST))} split_manifest.json")
    if os.path.exists(MANIFEST):
        m = json.load(open(MANIFEST))
        n = {s: sum(1 for r in m["records"] if r["split"] == s)
             for s in ("train", "val", "test")}
        print(f"      seed={m['seed']}  train={n['train']} val={n['val']} "
              f"test={n['test']}  masks={m['mask_coverage']}/{m['n_total']}")
    print(f"{tick(os.path.exists(os.path.join(VARIANTS, 'clahe_thresholds.json')))} "
          "variants/clahe_thresholds.json")
    print(f"{tick(os.path.exists(os.path.join(FIGURES, 'fig2_q.png')))} figures/fig2_q.png")
    ncfg = len(glob.glob(os.path.join(CONFIGS, "E*.json")))
    print(f"{tick(ncfg == 21)} configs/  ({ncfg}/21)")

    print("\nexperiments:")
    for exp in EXPERIMENTS:
        done = sum(os.path.exists(os.path.join(RESULTS, f"{exp}_s{s}", "metrics.json"))
                   for s in (0, 1, 2))
        print(f"  {tick(done == 3)} {exp:<16} {done}/3 seeds")
    print(f"\n{tick(os.path.exists(TABLE))} "
          "ablation_table.md")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "train", "table", "status"])
    ap.add_argument("experiment", nargs="?", default="all")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    {"prep": cmd_prep, "train": cmd_train,
     "table": cmd_table, "status": cmd_status}[args.stage](args)


if __name__ == "__main__":
    main()
