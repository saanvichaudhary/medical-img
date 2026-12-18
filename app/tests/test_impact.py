import pytest

from app.backend.impact import impact, impact_at_share


def test_perfect_order_matches_theory():
    # 10 TB of 100: ranked mean position 4.5, random mean position 49.5.
    labels = [1] * 10 + [0] * 90
    assert impact(labels, range(100)) == pytest.approx(45, abs=2)


def test_worst_order_is_negative():
    labels = [1] * 10 + [0] * 90
    assert impact(labels, range(99, -1, -1)) == pytest.approx(-45, abs=2)


def test_order_holds_case_indices_not_positions():
    # The only TB case is case 2, and it is read first.
    assert impact([0, 0, 1, 0], [2, 0, 3, 1]) == pytest.approx(1.5, abs=0.3)


def test_all_tb_gives_zero():
    assert impact([1, 1, 1], [2, 0, 1]) == 0


def test_is_repeatable():
    assert impact([0, 1, 0, 1], [1, 3, 0, 2]) == impact([0, 1, 0, 1], [1, 3, 0, 2])


def test_no_tb_cases():
    assert impact([0, 0], [0, 1]) is None


def test_rejects_incomplete_order():
    with pytest.raises(ValueError):
        impact([0, 1, 0], [0, 1])


# 60 TB of 120, ranked well but not perfectly.
HALF = [1] * 60 + [0] * 60
RANKING = sorted(range(120), key=lambda i: i + (45 if i % 3 == 0 else 0))


@pytest.mark.parametrize("share", [None, 0.5, 0.9])
def test_no_resampling_at_or_above_own_share(share):
    result = impact_at_share(HALF, RANKING, share)
    assert not result["resampled"]
    assert (result["tb"], result["n"]) == (60, 120)
    assert result["places"] == impact(HALF, RANKING)


def test_dropping_almost_nothing_matches_unresampled():
    # 59 of 60 TB cases kept: the resampling path must agree within noise.
    result = impact_at_share(HALF, RANKING, 0.496)
    assert result["resampled"] and result["tb"] == 59
    assert result["places"] == pytest.approx(impact(HALF, RANKING), abs=1)


@pytest.mark.parametrize("share, tb", [(0.05, 3), (0.10, 7), (0.25, 20)])
def test_resampled_share_and_size(share, tb):
    result = impact_at_share(HALF, RANKING, share)
    assert result["resampled"] and result["tb"] == tb
    assert result["n"] == 60 + tb
    assert result["tb"] / result["n"] == pytest.approx(share, abs=0.01)


def test_resampled_value_matches_theory():
    # Perfect ranking: 20 TB on top of 60 others, so 39.5 - 9.5 places.
    result = impact_at_share(HALF, range(120), 0.25)
    assert result["places"] == pytest.approx(30, abs=0.5)


def test_resampling_is_repeatable():
    from app.backend.impact import _impact_at_share
    first = impact_at_share(HALF, RANKING, 0.1)
    _impact_at_share.cache_clear()
    assert impact_at_share(HALF, RANKING, 0.1) == first


def test_keeps_at_least_one_tb_case():
    result = impact_at_share([1, 1, 0, 0, 0], range(5), 0.05)
    assert (result["tb"], result["n"]) == (1, 4)


def test_no_tb_cases_at_any_share():
    assert impact_at_share([0, 0], [0, 1], 0.05) is None
