"""What a model must provide to be used on the Live screen."""

from __future__ import annotations

from typing import Protocol, TypedDict

import numpy as np


class Prediction(TypedDict):
    score: float                # 0 to 1, higher looks more like TB
    mc_std: float               # spread of the score over repeat passes
    entropy: float              # 0 (sure) to 1 (completely unsure)
    heatmap_png: bytes | None   # transparent PNG to lay over the image
    in_scope: bool              # False when the image is unlike the training images


class PluginUnavailable(RuntimeError):
    """The model cannot run. The message is shown to the user."""


class Plugin(Protocol):
    name: str

    def status(self) -> str | None:
        """None when ready, otherwise a plain-language reason."""

    def predict(self, image: np.ndarray) -> Prediction:
        """image: 2-D uint8 grayscale, any size."""
