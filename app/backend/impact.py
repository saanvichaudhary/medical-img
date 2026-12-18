"""How much earlier true TB cases are read, compared with arrival order."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

ARRIVAL_ORDERS = 200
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
