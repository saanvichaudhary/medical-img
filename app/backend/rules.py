"""The sorting rule. Nothing else in the app knows how a group is chosen."""

from __future__ import annotations

DEFAULT_THR = 0.80

_RANK = {"HIGH": 2, "CHECK": 1, "LOW": 0}


def decide(p_tb: float, mc_std: float, entropy: float, thr: float) -> dict:
    """Return the group and a sort key; cases with a larger key are read first.

    The groups come in the order HIGH, CHECK, LOW. Inside a group, the higher TB
    score comes first. With one threshold for all cases this is the same order as
    sorting by score, so moving the threshold changes groups but not the order. mc_std and entropy are not used yet: they are passed in so
    that a rule using the spread can replace this one without other changes.
    """
    if max(p_tb, 1 - p_tb) < thr:
        group = "CHECK"
    else:
        group = "HIGH" if p_tb >= 0.5 else "LOW"
    return {"group": group, "key": _RANK[group] + p_tb}
