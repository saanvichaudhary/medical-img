"""The project's VGG19 model as a plugin. Model code is reused from tb/."""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np

from .base import PluginUnavailable, Prediction

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEIGHTS = ROOT / "weights" / "E0_none_s0" / "best.weights.h5"
MC_PASSES = 30
SIZE = 224


def _heatmap_png(cam: np.ndarray) -> bytes:
    """Colour the map and make weak areas transparent."""
    cam = cv2.resize(cam, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    cam = cam / cam.max() if cam.max() > 0 else np.zeros_like(cam)
    level = (cam * 255).astype(np.uint8)
    bgr = cv2.applyColorMap(level, cv2.COLORMAP_VIRIDIS)  # readable when colorblind
    alpha = (cam * 170).astype(np.uint8)
    return cv2.imencode(".png", np.dstack([bgr, alpha]))[1].tobytes()


class TbVgg19:
    """Expects weights at <run>/best.weights.h5, with <run> naming a file in configs/."""

    name = "VGG19 TB model"

    def __init__(self) -> None:
        self._weights = Path(os.environ.get("TB_WEIGHTS", DEFAULT_WEIGHTS))
        self._lock = threading.Lock()  # one image at a time, and one load
        self._loaded = None

    def status(self) -> str | None:
        if not self._weights.is_file():
            return "The trained model file is not installed on this computer."
        if not self._config_path().is_file():
            return (f"There is no settings file for the model run "
                    f"'{self._weights.parent.name}'.")
        return None

    def _config_path(self) -> Path:
        return ROOT / "configs" / f"{self._weights.parent.name}.json"

    def _load(self):
        if self._loaded is None:
            try:
                from tb.train import build_model, load_config

                cfg = load_config(str(self._config_path()))
                model, base = build_model(cfg)
                model.load_weights(str(self._weights))
            except Exception as exc:
                # Not remembered: the first load also downloads the ImageNet
                # weights, so a failure may be temporary.
                raise PluginUnavailable(
                    f"The model could not be loaded ({type(exc).__name__}). "
                    "Try again, or check the model file.") from exc
            self._loaded = cfg, model, base
        return self._loaded

    @staticmethod
    def _prepare(image: np.ndarray, variant: str) -> np.ndarray:
        """Same steps as scripts/build_variants.py, then the VGG19 input format."""
        from tensorflow.keras.applications.vgg19 import preprocess_input

        if variant == "fixed":
            image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
        elif variant == "adaptive":
            from tb.adaptive_clahe import AdaptiveCLAHE

            params = json.loads((ROOT / "results/clahe/clahe_thresholds.json").read_text())
            image, _ = AdaptiveCLAHE.from_params(params).process(image)
        small = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        return preprocess_input(np.stack([small] * 3, axis=-1)[None].astype(np.float32))

    def _in_scope(self, image: np.ndarray) -> bool:
        # TODO: input gate. Return False for images unlike the training X-rays
        # (not a chest X-ray, side view, poor exposure). The page already shows
        # an "Unfamiliar image" banner when this is False.
        return True

    def predict(self, image: np.ndarray) -> Prediction:
        with self._lock:
            problem = self.status()
            if problem:
                raise PluginUnavailable(problem)
            cfg, model, base = self._load()

            import tensorflow as tf
            from tb.phase3_infer import gradcam, head_forward

            x = tf.convert_to_tensor(self._prepare(image, cfg["variant"]))
            # Dropout is only in the head, so the backbone needs to run just once.
            features = base(x, training=False)
            passes = np.array([float(np.asarray(head_forward(model, features, mc=True)).item())
                               for _ in range(MC_PASSES)])
            cam, _ = gradcam(model, base, x)

        score = float(passes.mean())
        q = float(np.clip(score, 1e-9, 1 - 1e-9))
        return {
            "score": score,
            "mc_std": float(passes.std()),
            "entropy": float(-(q * np.log2(q) + (1 - q) * np.log2(1 - q))),
            "heatmap_png": _heatmap_png(cam[0]),
            "in_scope": self._in_scope(image),
        }
