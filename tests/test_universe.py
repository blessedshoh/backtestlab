import pytest

from backtestlab.universe import UNIVERSE, select

LABELS = ("3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr")


def test_universe_is_the_eight_tenors_in_order() -> None:
    assert tuple(t.label for t in UNIVERSE) == LABELS


def test_select_returns_maturity_order() -> None:
    assert select(["10 Yr", "2 Yr"]) == (3, 7)


def test_select_rejects_unknown_label() -> None:
    with pytest.raises(ValueError, match="4 Yr") as info:
        select(["4 Yr"])
    assert "10 Yr" in str(info.value)


def test_select_rejects_empty_and_repeats() -> None:
    with pytest.raises(ValueError, match="empty"):
        select([])
    with pytest.raises(ValueError, match="2 Yr"):
        select(["2 Yr", "5 Yr", "2 Yr"])
