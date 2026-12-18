import pytest

from app.backend.rules import decide


@pytest.mark.parametrize("p, group", [
    (0.95, "HIGH"), (0.80, "HIGH"), (0.79, "CHECK"), (0.50, "CHECK"),
    (0.21, "CHECK"), (0.10, "LOW"),
])
def test_groups_at_threshold_080(p, group):
    assert decide(p, 0.0, 0.0, 0.80)["group"] == group


def test_lowest_threshold_never_says_check():
    assert decide(0.5, 0, 0, 0.5)["group"] == "HIGH"
    assert decide(0.49, 0, 0, 0.5)["group"] == "LOW"


def test_key_orders_groups_then_score():
    ranked = [0.99, 0.85, 0.70, 0.30, 0.15, 0.01]
    keys = [decide(p, 0, 0, 0.8)["key"] for p in ranked]
    assert keys == sorted(keys, reverse=True)


def test_extreme_scores_do_not_cross_groups():
    # A certain LOW must stay below every CHECK, and CHECK below every HIGH.
    assert decide(0.0, 0, 0, 0.8)["key"] < decide(0.21, 0, 0, 0.8)["key"]
    assert decide(0.79, 0, 0, 0.8)["key"] < decide(0.80, 0, 0, 0.8)["key"]
