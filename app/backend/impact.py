"""How much earlier true TB cases are read, compared with arrival order."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np

ARRIVAL_ORDERS = 200
DRAWS = 200
SEED = 0


def impact(labels: Sequence[int], order: Sequence[int]) -> float | None:
    """Mean number of places earlier that TB cases appear in the ranked order.

    labels[i] is 1 when case i is a true TB case. order lists case indices, first
    read first. Arrival order is unknown, so the result is the average over 200
    random ones. Negative means later. None when there are no TB cases.
    """
    tb = np.asarray(labels) == 1
    n = len(tb)
    if sorted(order) != list(range(n)):
        raise ValueError("order must list every case exactly once")
    if not tb.any():
        return None

    ranked = np.empty(n, dtype=int)
    ranked[np.asarray(order)] = np.arange(n)
    rng = np.random.default_rng(SEED)
    arrival = np.array([rng.permutation(n) for _ in range(ARRIVAL_ORDERS)])
    return float((arrival[:, tb] - ranked[tb]).mean())


def impact_at_share(labels: Sequence[int], order: Sequence[int],
                    share: float | None = None) -> dict | None:
    """The impact if TB cases made up the given share of the list.

    Below the list's own share, TB cases are dropped at random until the share is
    met, keeping every other case and the ranked order. The result is the average
    over 200 such draws. At or above the own share, or with share=None, the list is
    used unchanged: there are no extra TB cases to add.

    Returns places, tb and n for the list that was measured, and whether it was
    resampled. tb / n can miss the requested share slightly in a short list,
    because cases are whole. None when there are no TB cases.
    """
    return _impact_at_share(tuple(labels), tuple(order), share)


# The threshold slider asks again for the same order many times.
@lru_cache(maxsize=256)
def _impact_at_share(labels: tuple, order: tuple, share: float | None) -> dict | None:
    y = np.asarray(labels)
    tb, other = np.flatnonzero(y == 1), np.flatnonzero(y != 1)
    if not len(tb):
        return None
    keep = len(tb) if share is None else max(1, round(share * len(other) / (1 - share)))
    if keep >= len(tb):
        return {"places": impact(labels, order), "tb": len(tb), "n": len(y),
                "resampled": False}

    ranked = np.asarray(order)
    rng = np.random.default_rng(SEED)
    results = []
    for _ in range(DRAWS):
        kept = np.zeros(len(y), dtype=bool)
        kept[other] = True
        kept[rng.choice(tb, keep, replace=False)] = True
        # The kept cases in ranked order, renumbered from 0.
        smaller = y[ranked[kept[ranked]]]
        results.append(impact(smaller, range(len(smaller))))
    return {"places": float(np.mean(results)), "tb": keep, "n": len(other) + keep,
            "resampled": True}
