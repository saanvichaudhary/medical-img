"""
train.py — one training run, fully specified by one JSON config.

Everything that varies between ablation rows (preprocessing variant, seed, SimAM on/off,
which hospital to train on) is a config key. Nothing is edited by hand between
runs, so the ablation table cannot drift out of sync with the code that
produced it.

Protocol follows the base paper (Murugesan et al., JBHI 2024): VGG19 /
ImageNet, frozen base + new binary head for 15 epochs, then unfreeze the last
30% of base layers for 5 epochs at a lower learning rate, 224x224, batch 32,
Adam, binary cross-entropy. The ONE deliberate change is that checkpointing now
selects on a real validation split instead of the test set.

Writes to results/<name>/:
    metrics.json      point metrics for this run
    predictions.csv   per-image probability — needed for bootstrap CIs,
                      calibration, and the coverage curve. Do not delete.
    history.json      real training curves (use these, never invent them)
    model.keras       optional, --save-model

Usage
-----
    python -m tb.train --config configs/E0_none_s0.json
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

DEFAULTS = dict(
    name="run",
    variant="none",              # none | fixed | adaptive
    seed=0,
    use_simam=False,
    dropout=0.3,                 # kept > 0 so MC-dropout works later without retraining
    epochs_head=15,
    epochs_ft=5,
    lr_head=0.001,               # base paper says 0.01; that was unstable here
    lr_ft=0.00001,
    batch_size=32,
    unfreeze_frac=0.30,
    augment=False,               # base paper used none; keep off for a faithful E0
    train_sources=None,          # e.g. ["shenzhen"] for external validation (E6)
    test_sources=None,           # e.g. ["montgomery"]
    img_size=224,
)


def load_config(path: str) -> dict:
    with open(path) as f:
        user = json.load(f)
    cfg = {**DEFAULTS, **user}
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"unknown config keys: {sorted(unknown)}")
    return cfg


def set_seeds(seed: int) -> None:
    import tensorflow as tf
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


def select(records, split, sources):
    rows = [r for r in records if r["split"] == split]
    if sources:
        rows = [r for r in rows if r["source"] in sources]
    return rows


def make_dataset(rows, variant_dir, cfg, training: bool):
    import tensorflow as tf
    from tensorflow.keras.applications.vgg19 import preprocess_input

    paths = [os.path.join(variant_dir, r["filename"]) for r in rows]
    labels = [float(r["label"]) for r in rows]

    def _load(path, label):
        img = tf.io.read_file(path)
        img = tf.image.decode_png(img, channels=3)
        img = tf.image.resize(img, (cfg["img_size"], cfg["img_size"]))
        img = tf.cast(img, tf.float32)
        return preprocess_input(img), label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=cfg["seed"], reshuffle_each_iteration=True)
    ds = ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(cfg["batch_size"]).prefetch(tf.data.AUTOTUNE)
    return ds


def build_model(cfg):
    import tensorflow as tf
    from tensorflow import keras

    base = keras.applications.VGG19(
        include_top=False, weights="imagenet",
        input_shape=(cfg["img_size"], cfg["img_size"], 3))
    base.trainable = False

    inp = keras.Input((cfg["img_size"], cfg["img_size"], 3))
    x = base(inp, training=False)
    if cfg["use_simam"]:
        from tb.simam import SimAM
        x = SimAM(name="simam")(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    # Dropout stays in the graph at inference time for MC-dropout (E4).
    x = keras.layers.Dropout(cfg["dropout"], name="mc_dropout")(x)
    out = keras.layers.Dense(1, activation="sigmoid", name="tb_head")(x)

    model = keras.Model(inp, out, name=cfg["name"])
    return model, base


def unfreeze_top(base, frac: float) -> int:
    """Unfreeze the last `frac` of base layers — the base paper's 30% rule."""
    n = len(base.layers)
    k = max(1, int(round(n * frac)))
    base.trainable = True
    for layer in base.layers[:-k]:
        layer.trainable = False
    return k


def binary_metrics(y_true, prob, thr=0.5) -> dict:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y_true).astype(int)
    p = np.asarray(prob).astype(float)
    yhat = (p >= thr).astype(int)

    tp = int(((yhat == 1) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    try:
        auroc = float(roc_auc_score(y, p)) if len(set(y)) > 1 else float("nan")
    except Exception:
        auroc = float("nan")

    return dict(n=len(y), accuracy=(tp + tn) / len(y), precision=prec,
                recall=rec, specificity=spec, f1=f1, auroc=auroc,
                tp=tp, tn=tn, fp=fp, fn=fn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--manifest", default="configs/split_manifest.json")
    ap.add_argument("--variants-root", default="variants")
    ap.add_argument("--results-root", default="results")
    ap.add_argument("--save-model", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seeds(cfg["seed"])

    import tensorflow as tf
    from tensorflow import keras

    with open(args.manifest) as f:
        records = json.load(f)["records"]

    variant_dir = os.path.join(args.variants_root, cfg["variant"])
    if not os.path.isdir(variant_dir):
        raise SystemExit(f"missing {variant_dir} — run build_variants.py first")

    train_rows = select(records, "train", cfg["train_sources"])
    val_rows = select(records, "val", cfg["train_sources"])
    ts, tr = cfg["test_sources"], cfg["train_sources"]
    if ts and tr and not (set(ts) & set(tr)):
        # cross-source: nothing from these sources was seen in training,
        # so the entire source is held out, not just its test slice
        test_rows = [r for r in records if r["source"] in ts]
    else:
        test_rows = select(records, "test", ts)

    print(f"[{cfg['name']}] variant={cfg['variant']} seed={cfg['seed']} "
          f"simam={cfg['use_simam']}")
    print(f"  train {len(train_rows)} | val {len(val_rows)} | test {len(test_rows)}")
    if cfg["train_sources"] or cfg["test_sources"]:
        print(f"  EXTERNAL VALIDATION: train on {cfg['train_sources']} "
              f"-> test on {cfg['test_sources']}")

    ds_tr = make_dataset(train_rows, variant_dir, cfg, training=True)
    ds_va = make_dataset(val_rows, variant_dir, cfg, training=False)
    ds_te = make_dataset(test_rows, variant_dir, cfg, training=False)

    out_dir = os.path.join(args.results_root, cfg["name"])
    os.makedirs(out_dir, exist_ok=True)
    ckpt = os.path.join(out_dir, "best.weights.h5")

    model, base = build_model(cfg)
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr_head"]),
                  loss="binary_crossentropy", metrics=["accuracy"])

    cb = [
        # Selects on VALIDATION loss, never on test.
        keras.callbacks.ModelCheckpoint(ckpt, monitor="val_loss",
                                        save_best_only=True,
                                        save_weights_only=True, verbose=0),
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=6,
                                      restore_best_weights=False),
    ]

    print("\n--- phase 1: frozen base, train head ---")
    h1 = model.fit(ds_tr, validation_data=ds_va,
                   epochs=cfg["epochs_head"], callbacks=cb, verbose=2)

    k = unfreeze_top(base, cfg["unfreeze_frac"])
    print(f"\n--- phase 2: fine-tune last {k}/{len(base.layers)} base layers ---")
    model.compile(optimizer=keras.optimizers.Adam(cfg["lr_ft"]),
                  loss="binary_crossentropy", metrics=["accuracy"])
    h2 = model.fit(ds_tr, validation_data=ds_va,
                   initial_epoch=len(h1.history["loss"]),
                   epochs=len(h1.history["loss"]) + cfg["epochs_ft"],
                   callbacks=cb, verbose=2)

    if os.path.exists(ckpt):
        model.load_weights(ckpt)
        print("\nrestored best-validation weights")

    # ---- evaluate --------------------------------------------------------
    prob_te = model.predict(ds_te, verbose=0).ravel()
    prob_va = model.predict(ds_va, verbose=0).ravel()
    y_te = np.array([r["label"] for r in test_rows])
    y_va = np.array([r["label"] for r in val_rows])

    metrics = dict(
        config=cfg,
        test=binary_metrics(y_te, prob_te),
        val=binary_metrics(y_va, prob_va),
    )
    for src in ("montgomery", "shenzhen"):
        idx = [i for i, r in enumerate(test_rows) if r["source"] == src]
        if len(idx) >= 10:
            metrics[f"test_{src}"] = binary_metrics(y_te[idx], prob_te[idx])

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    import csv
    with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "filename", "source", "label", "prob"])
        for rows, probs, sp in ((test_rows, prob_te, "test"), (val_rows, prob_va, "val")):
            for r, p in zip(rows, probs):
                w.writerow([sp, r["filename"], r["source"], r["label"], f"{p:.6f}"])

    hist = {k_: list(map(float, v)) for k_, v in h1.history.items()}
    for k_, v in h2.history.items():
        hist.setdefault(k_, []).extend(map(float, v))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(hist, f, indent=2)

    if args.save_model:
        model.save(os.path.join(out_dir, "model.keras"))

    t = metrics["test"]
    print("\n" + "=" * 54)
    print(f"TEST  n={t['n']}  acc={t['accuracy']*100:.2f}  prec={t['precision']*100:.2f}  "
          f"rec={t['recall']*100:.2f}  spec={t['specificity']*100:.2f}  "
          f"f1={t['f1']*100:.2f}  auroc={t['auroc']:.4f}")
    print("=" * 54)
    print(f"artifacts -> {out_dir}")
    print("Single-seed numbers are noise on this test size. "
          "Run 3 seeds, then aggregate.py.")


if __name__ == "__main__":
    main()
