"""
phase3_infer.py — MC dropout + Grad-CAM lung overlap, from saved weights.

No retraining. For each run it reloads best.weights.h5 and computes, per image:

    prob            deterministic probability (dropout off)
    mc_mean/mc_std  N stochastic passes with dropout ACTIVE
    entropy         predictive entropy of mc_mean  -> uncertainty signal
    lung_frac       fraction of Grad-CAM energy inside the lung mask
    cam_iou/dice    overlap of the thresholded CAM with the mask

Two signals, two failure modes. Entropy catches "the model is unsure".
lung_frac catches "the model is confident for the wrong reason" — attention
outside the lungs means the prediction rests on collimation edges, text
markers, or scanner artefacts. A model can be confidently wrong with low
entropy; it cannot easily be confidently wrong with high lung_frac.

Speed note: features are computed once per image and only the small head is
re-run N times, so 30 MC passes cost almost nothing.

Usage
-----
    python -m tb.phase3_infer --run E3b_none_simam_s0 --mc 30
    python -m tb.phase3_infer --all --mc 30
"""

from __future__ import annotations

import argparse
import csv
import json
import os

import cv2
import numpy as np

from tb.train import build_model, load_config

EPS = 1e-9


def load_batch(paths, size=224):
    from tensorflow.keras.applications.vgg19 import preprocess_input
    imgs = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        imgs.append(np.stack([im] * 3, axis=-1))
    return preprocess_input(np.asarray(imgs, dtype=np.float32))


def head_forward(model, f, mc: bool):
    """Run everything after the VGG19 base. Dropout active only when mc=True."""
    import tensorflow as tf
    h = f
    for layer in model.layers[2:]:
        if isinstance(layer, tf.keras.layers.Dropout):
            h = layer(h, training=mc)
        else:
            h = layer(h, training=False)
    return h


def gradcam(model, base, x):
    """CAM at the base's output resolution (7x7 for VGG19 at 224)."""
    import tensorflow as tf
    with tf.GradientTape() as tape:
        f = base(x, training=False)
        tape.watch(f)
        score = head_forward(model, f, mc=False)
    grads = tape.gradient(score, f)                       # (B,7,7,C)
    w = tf.reduce_mean(grads, axis=[1, 2], keepdims=True)  # channel weights
    cam = tf.nn.relu(tf.reduce_sum(w * f, axis=-1))        # (B,7,7)
    return cam.numpy(), np.asarray(score).ravel()


def overlap_metrics(cam, mask, size=224):
    """cam: 7x7 float. mask: 224x224 binary. Returns (lung_frac, iou, dice)."""
    cam = cv2.resize(cam, (size, size), interpolation=cv2.INTER_LINEAR)
    if cam.max() > EPS:
        cam = cam / cam.max()
    total = cam.sum()
    if total < EPS:
        return np.nan, np.nan, np.nan
    m = mask > 0
    lung_frac = float(cam[m].sum() / total)
    # binarise the CAM at its 75th percentile — the "attended" region
    hot = cam >= np.percentile(cam, 75)
    inter = np.logical_and(hot, m).sum()
    union = np.logical_or(hot, m).sum()
    iou = float(inter / union) if union else np.nan
    dice = float(2 * inter / (hot.sum() + m.sum())) if (hot.sum() + m.sum()) else np.nan
    return lung_frac, iou, dice


def process_run(run: str, root: str, manifest: dict, mc_n: int,
                variants_root: str, batch: int = 16):
    import tensorflow as tf

    run_dir = os.path.join(root, run)
    cfg_path = os.path.join(run_dir, "metrics.json")
    weights = os.path.join(run_dir, "best.weights.h5")
    if not os.path.exists(weights):
        print(f"  {run}: no best.weights.h5, skipping")
        return
    cfg = json.load(open(cfg_path))["config"]

    model, base = build_model(cfg)
    model.load_weights(weights)

    records = manifest["records"]
    ts, tr = cfg.get("test_sources"), cfg.get("train_sources")
    if ts and tr and not (set(ts) & set(tr)):
        test_rows = [r for r in records if r["source"] in ts]
    else:
        test_rows = [r for r in records if r["split"] == "test"
                     and (not ts or r["source"] in ts)]
    val_rows = [r for r in records if r["split"] == "val"
                and (not tr or r["source"] in tr)]

    img_dir = os.path.join(variants_root, cfg["variant"])
    mask_dir = os.path.join(variants_root, "masks")
    out_rows = []

    for split, rows in (("val", val_rows), ("test", test_rows)):
        for i in range(0, len(rows), batch):
            chunk = rows[i:i + batch]
            x = load_batch([os.path.join(img_dir, r["filename"]) for r in chunk])
            x = tf.convert_to_tensor(x)

            f = base(x, training=False)
            det = np.asarray(head_forward(model, f, mc=False)).ravel()

            mc = np.stack([np.asarray(head_forward(model, f, mc=True)).ravel()
                           for _ in range(mc_n)])          # (N, B)
            mc_mean, mc_std = mc.mean(axis=0), mc.std(axis=0)

            cams, _ = gradcam(model, base, x)

            for j, r in enumerate(chunk):
                mp = float(np.clip(mc_mean[j], EPS, 1 - EPS))
                ent = float(-(mp * np.log2(mp) + (1 - mp) * np.log2(1 - mp)))
                lf = iou = dice = np.nan
                mpath = os.path.join(mask_dir, r["filename"])
                if os.path.exists(mpath):
                    mask = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
                    if mask is not None:
                        lf, iou, dice = overlap_metrics(cams[j], mask)
                out_rows.append(dict(
                    split=split, filename=r["filename"], source=r["source"],
                    label=r["label"], prob=round(float(det[j]), 6),
                    mc_mean=round(float(mc_mean[j]), 6),
                    mc_std=round(float(mc_std[j]), 6),
                    entropy=round(ent, 6),
                    lung_frac=round(lf, 6) if lf == lf else "",
                    cam_iou=round(iou, 6) if iou == iou else "",
                    cam_dice=round(dice, 6) if dice == dice else ""))

    out = os.path.join(run_dir, "phase3.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)

    te = [r for r in out_rows if r["split"] == "test"]
    lf = np.array([r["lung_frac"] for r in te if r["lung_frac"] != ""], dtype=float)
    print(f"  {run}: {len(out_rows)} rows, lung_frac available for "
          f"{len(lf)}/{len(te)} test images, mean={lf.mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--manifest", default="configs/split_manifest.json")
    ap.add_argument("--variants-root", default="variants")
    ap.add_argument("--run", default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--mc", type=int, default=30)
    args = ap.parse_args()

    manifest = json.load(open(args.manifest))
    runs = ([args.run] if args.run
            else sorted(d for d in os.listdir(args.results)
                        if os.path.isdir(os.path.join(args.results, d))))
    if not args.all and not args.run:
        raise SystemExit("pass --run NAME or --all")

    print(f"MC passes: {args.mc}")
    for r in runs:
        process_run(r, args.results, manifest, args.mc, args.variants_root)
    print("\nwrote phase3.csv per run. Next: selective.py")


if __name__ == "__main__":
    main()
