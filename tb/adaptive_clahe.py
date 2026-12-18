"""
Adaptive CLAHE for chest radiographs — Contribution #1.

Instead of applying CLAHE with a fixed clip limit to every image (the field
default, clipLimit=2.0 / 8x8, repeated across papers without justification),
this computes a per-image "enhancement need" score Q from contrast and entropy,
and maps Q to a continuous clip limit. Images that are already well exposed get
clip_limit = 0 and are passed through untouched, which avoids amplifying noise
into lesion-like artifacts.

All thresholds are fitted from the TRAINING SPLIT ONLY. Nothing here is
hand-picked. Calibration uses no labels, so fitting on the full training split
is not leakage.

API
---
    feats = compute_contrast_features(gray)          -> (rms_contrast, entropy)
    params = fit_thresholds_from_dataset(paths)      -> dict (save as JSON)
    proc = AdaptiveCLAHE.from_params(params)
    out, info = proc.process(gray)                   -> (uint8 image, dict)

`info` always contains: contrast, entropy, contrast_norm, entropy_norm, Q,
clip_limit, applied.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Iterable

import cv2
import numpy as np

TILE_GRID = (8, 8)
CLIP_MIN = 1.0
CLIP_MAX = 4.0
SKIP_PCTL = 25.0   # Q below this percentile of the training set -> skip CLAHE
MAX_PCTL = 90.0    # Q above this percentile -> clamp to CLIP_MAX
FEAT_LO_PCTL = 2.0
FEAT_HI_PCTL = 98.0


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def compute_contrast_features(gray: np.ndarray) -> tuple[float, float]:
    """RMS contrast (std/mean) and Shannon entropy of the intensity histogram."""
    if gray.ndim != 2:
        raise ValueError(f"expected 2-D grayscale, got shape {gray.shape}")

    g = gray.astype(np.float64)
    mean = g.mean()
    rms_contrast = float(g.std() / mean) if mean > 1e-8 else 0.0

    hist = np.bincount(gray.astype(np.uint8).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())

    return rms_contrast, entropy


def _read_gray(path: str) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return img


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def fit_thresholds_from_dataset(paths: Iterable[str], verbose: bool = True) -> dict:
    """
    One-time calibration pass. `paths` must be the TRAINING images only.

    Returns a params dict suitable for AdaptiveCLAHE.from_params() and for
    json.dump(). Save it — it is what makes the method reproducible and what
    you cite in the Methods section as data-driven.
    """
    paths = [str(p) for p in paths]
    contrasts, entropies, used = [], [], []

    for p in paths:
        g = _read_gray(p)
        if g is None:
            continue
        c, e = compute_contrast_features(g)
        contrasts.append(c)
        entropies.append(e)
        used.append(p)

    if len(used) < 20:
        raise RuntimeError(
            f"only {len(used)} readable images — refusing to calibrate on this. "
            "Check the paths."
        )

    contrasts = np.asarray(contrasts)
    entropies = np.asarray(entropies)

    c_lo, c_hi = np.percentile(contrasts, [FEAT_LO_PCTL, FEAT_HI_PCTL])
    e_lo, e_hi = np.percentile(entropies, [FEAT_LO_PCTL, FEAT_HI_PCTL])

    c_norm = np.clip((contrasts - c_lo) / max(c_hi - c_lo, 1e-8), 0, 1)
    e_norm = np.clip((entropies - e_lo) / max(e_hi - e_lo, 1e-8), 0, 1)
    q = 0.5 * (1 - c_norm) + 0.5 * (1 - e_norm)

    params = dict(
        n_calibration_images=len(used),
        contrast_lo=float(c_lo), contrast_hi=float(c_hi),
        entropy_lo=float(e_lo), entropy_hi=float(e_hi),
        skip_threshold=float(np.percentile(q, SKIP_PCTL)),
        max_threshold=float(np.percentile(q, MAX_PCTL)),
        clip_min=CLIP_MIN, clip_max=CLIP_MAX,
        tile_grid=list(TILE_GRID),
        q_percentiles={str(int(p)): float(np.percentile(q, p))
                       for p in (5, 25, 50, 75, 95)},
    )

    if verbose:
        print(f"[calib] images                : {len(used)}")
        print(f"[calib] contrast p2/p98       : {c_lo:.4f} / {c_hi:.4f}")
        print(f"[calib] entropy  p2/p98       : {e_lo:.4f} / {e_hi:.4f}")
        print(f"[calib] Q skip (p{SKIP_PCTL:.0f})         : {params['skip_threshold']:.4f}")
        print(f"[calib] Q max  (p{MAX_PCTL:.0f})         : {params['max_threshold']:.4f}")
        print(f"[calib] expected skip rate    : ~{SKIP_PCTL:.0f}% of images")

    return params


# --------------------------------------------------------------------------
# Processor
# --------------------------------------------------------------------------
@dataclass
class AdaptiveCLAHE:
    contrast_lo: float
    contrast_hi: float
    entropy_lo: float
    entropy_hi: float
    skip_threshold: float
    max_threshold: float
    clip_min: float = CLIP_MIN
    clip_max: float = CLIP_MAX
    tile_grid: tuple = TILE_GRID

    @classmethod
    def from_params(cls, params: dict) -> "AdaptiveCLAHE":
        keep = {k: v for k, v in params.items()
                if k in cls.__dataclass_fields__}
        if "tile_grid" in keep:
            keep["tile_grid"] = tuple(keep["tile_grid"])
        return cls(**keep)

    @classmethod
    def from_json(cls, path: str) -> "AdaptiveCLAHE":
        with open(path) as f:
            return cls.from_params(json.load(f))

    def to_json(self, path: str) -> None:
        d = asdict(self)
        d["tile_grid"] = list(d["tile_grid"])
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    # -- core -------------------------------------------------------------
    def score(self, gray: np.ndarray) -> dict:
        c, e = compute_contrast_features(gray)
        c_n = float(np.clip((c - self.contrast_lo)
                            / max(self.contrast_hi - self.contrast_lo, 1e-8), 0, 1))
        e_n = float(np.clip((e - self.entropy_lo)
                            / max(self.entropy_hi - self.entropy_lo, 1e-8), 0, 1))
        q = 0.5 * (1 - c_n) + 0.5 * (1 - e_n)
        return dict(contrast=c, entropy=e, contrast_norm=c_n,
                    entropy_norm=e_n, Q=float(q))

    def clip_limit_for(self, q: float) -> float:
        if q <= self.skip_threshold:
            return 0.0
        if q >= self.max_threshold:
            return float(self.clip_max)
        span = max(self.max_threshold - self.skip_threshold, 1e-8)
        t = (q - self.skip_threshold) / span
        return float(self.clip_min + t * (self.clip_max - self.clip_min))

    def process(self, gray: np.ndarray) -> tuple[np.ndarray, dict]:
        """Returns (uint8 image, info). info['applied'] is False when skipped."""
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        info = self.score(gray)
        clip = self.clip_limit_for(info["Q"])
        info["clip_limit"] = clip
        info["applied"] = clip > 0.0

        if clip <= 0.0:
            return gray, info

        op = cv2.createCLAHE(clipLimit=clip, tileGridSize=tuple(self.tile_grid))
        return op.apply(gray), info


__all__ = [
    "compute_contrast_features",
    "fit_thresholds_from_dataset",
    "AdaptiveCLAHE",
]
