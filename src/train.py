"""Train and evaluate VGG19 on one CLAHE variant.

Ported from model/VGG_19.py in github.com/Subramaniam-dot/e-HealthcareFaaS (MIT,
see THIRD_PARTY_NOTICES.md), with the Keras 3 fixes built in. Two phases: train a
new sigmoid head on the frozen ImageNet backbone, then reload the best head and
fine-tune the last backbone layers.

Upstream behaviour kept on purpose, so results stay comparable:
  * pixels go in as 0-255, without vgg19.preprocess_input
  * the test split doubles as validation data, and picks the best head checkpoint

    python src/train.py --variant none
    python src/train.py --variant adaptive --smoke
"""

from __future__ import annotations

import argparse
import json

import tensorflow as tf

from data import ROOT, check_split, count_images
from helper_functions import create_tensorboard_callback, plot_loss_curves
from preprocess import VARIANTS, processed_dir

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
UNFROZEN_LAYERS = 3  # block5_conv3, block5_conv4, block5_pool


@tf.keras.utils.register_keras_serializable(package="medical_img")
class ExpandChannelLayer(tf.keras.layers.Layer):
    """Repeat a grayscale channel three times, as VGG19 expects RGB."""

    def call(self, inputs):
        return tf.tile(inputs, [1, 1, 1, 3])

    def compute_output_shape(self, input_shape):
        return (*input_shape[:3], 3)


def load_split(folder, shuffle: bool, seed: int) -> tf.data.Dataset:
    return tf.keras.utils.image_dataset_from_directory(
        folder, image_size=IMG_SIZE, label_mode="binary", color_mode="grayscale",
        batch_size=BATCH_SIZE, shuffle=shuffle, seed=seed,
    )


def build_model() -> tuple[tf.keras.Model, tf.keras.Model]:
    base = tf.keras.applications.VGG19(include_top=False)
    base.trainable = False
    inputs = tf.keras.layers.Input(shape=(*IMG_SIZE, 1), name="input_layer")
    x = ExpandChannelLayer(name="expand_channel_layer")(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_average_pooling")(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="output_layer")(x)
    return tf.keras.Model(inputs, outputs), base


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    m = tf.keras.metrics
    model.compile(
        loss=tf.keras.losses.BinaryCrossentropy(),
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        # Named explicitly: the second compile() would otherwise add "_1".
        metrics=[
            m.BinaryAccuracy(name="binary_accuracy"), m.BinaryIoU(name="binary_iou"),
            m.TrueNegatives(name="tn"), m.TruePositives(name="tp"),
            m.FalsePositives(name="fp"), m.FalseNegatives(name="fn"),
        ],
    )


def evaluate(model: tf.keras.Model, test: tf.data.Dataset) -> dict[str, float]:
    r = {k: float(v) for k, v in model.evaluate(test, return_dict=True, verbose=0).items()}
    tp, fp, fn = r["tp"], r["fp"], r["fn"]
    r["precision"] = tp / (tp + fp) if tp + fp else 0.0
    r["recall"] = tp / (tp + fn) if tp + fn else 0.0
    r["f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return r


def run(args: argparse.Namespace) -> dict:
    source = processed_dir(args.smoke) / args.variant
    if not source.exists():
        raise SystemExit(f"{source} not found. Run src/preprocess.py first.")
    check_split(count_images(source), args.smoke)

    tf.keras.utils.set_random_seed(args.seed)
    out = ROOT / "outputs" / ("smoke" if args.smoke else "") / args.variant
    out.mkdir(parents=True, exist_ok=True)

    train = load_split(source / "train", True, args.seed).prefetch(tf.data.AUTOTUNE)
    test = load_split(source / "test", False, args.seed).cache()

    model, base = build_model()
    histories = []

    print(f"\n== Head: {args.epochs} epochs at lr={args.head_lr} ==")
    compile_model(model, args.head_lr)
    checkpoint = str(out / "checkpoint.weights.h5")
    histories.append(model.fit(
        train, validation_data=test, epochs=args.epochs,
        callbacks=[
            create_tensorboard_callback(ROOT / "logs", f"{out.relative_to(ROOT / 'outputs')}/head"),
            tf.keras.callbacks.ModelCheckpoint(
                checkpoint, save_weights_only=True, save_best_only=True, verbose=1),
        ],
    ))
    model.load_weights(checkpoint)
    results = {"head": evaluate(model, test)}

    if args.fine_tune_epochs:
        print(f"\n== Fine-tune: {args.fine_tune_epochs} epochs at lr={args.fine_tune_lr} ==")
        base.trainable = True
        for layer in base.layers[:-UNFROZEN_LAYERS]:
            layer.trainable = False
        compile_model(model, args.fine_tune_lr)
        histories.append(model.fit(
            train, validation_data=test, epochs=args.epochs + args.fine_tune_epochs,
            initial_epoch=args.epochs,
            callbacks=[create_tensorboard_callback(
                ROOT / "logs", f"{out.relative_to(ROOT / 'outputs')}/fine_tune")],
        ))
    results["final"] = evaluate(model, test)

    model.save(out / "VGG19-model.keras")
    plot_loss_curves(histories, out / "curves.png")
    with open(out / "metrics.json", "w") as f:
        json.dump({"args": vars(args), **results}, f, indent=2)

    print(f"\n{args.variant}: test accuracy {results['final']['binary_accuracy']:.4f}, "
          f"F1 {results['final']['f1']:.4f}  ->  {out}")
    if args.smoke:
        print("Smoke run: this shows the pipeline works. The accuracy means nothing.")
    return results


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--variant", choices=VARIANTS, default="none")
    p.add_argument("--epochs", type=int, help="head epochs (default 15, smoke 1)")
    # Upstream says 5 but restarts from the last head epoch, so it really runs 6.
    p.add_argument("--fine-tune-epochs", type=int, help="default 6, smoke 1")
    p.add_argument("--head-lr", type=float, default=1e-2)
    p.add_argument("--fine-tune-lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="use the 40/16 subset")
    args = p.parse_args(argv)
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 15
    if args.fine_tune_epochs is None:
        args.fine_tune_epochs = 1 if args.smoke else 6
    if args.epochs < 1 or args.fine_tune_epochs < 0:
        p.error("--epochs must be >= 1 and --fine-tune-epochs >= 0")
    return args


if __name__ == "__main__":
    run(parse_args())
