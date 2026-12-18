import pytest

from app.backend.impact import impact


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
