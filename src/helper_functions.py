"""Training callbacks and plots."""

from __future__ import annotations

import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display in a Codespace; plots are saved to files
import matplotlib.pyplot as plt
import tensorflow as tf


def create_tensorboard_callback(dir_name, experiment_name) -> tf.keras.callbacks.TensorBoard:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = Path(dir_name) / experiment_name / stamp
    print(f"Saving TensorBoard log files to: {log_dir}")
    return tf.keras.callbacks.TensorBoard(log_dir=str(log_dir))


def plot_loss_curves(histories, path) -> None:
    """Plot loss and accuracy over one or more consecutive fit() histories.

    A dashed line marks each point where a new fit() began (fine-tuning).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = (("loss", "Loss"), ("binary_accuracy", "Accuracy"))
    for ax, (key, title) in zip(axes, panels):
        for prefix, label in (("", "Training"), ("val_", "Test")):
            values = [v for h in histories for v in h.history[prefix + key]]
            ax.plot(range(1, len(values) + 1), values, marker=".", label=label)
        start = 0
        for h in histories[:-1]:
            start += len(h.history[key])
            ax.axvline(start + 0.5, color="grey", linestyle="--", label="Start fine-tuning")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
