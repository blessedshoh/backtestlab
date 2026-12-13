"""The returns matrix: row d is r(d), the return from the close of d to the close of d+1."""

import math
from collections.abc import Callable, Sequence
from datetime import date

import numpy as np
import pytest
from bondlab.data.treasury import TENORS, TreasuryDay

from backtestlab.market import MarketHistory, build_history, day_returns, extend_history
from backtestlab.universe import UNIVERSE

SameHistory = Callable[[MarketHistory, MarketHistory], None]


def test_shapes_and_percent_yields(
    small_days: Sequence[TreasuryDay], small_market: MarketHistory
) -> None:
    assert small_market.days == tuple(d.day for d in small_days)
    assert small_market.yields.shape == (6, 8)
    assert small_market.funding.shape == (6,)
    for name in ("total", "carry_roll", "rates", "dv01"):
        assert getattr(small_market, name).shape == (6, 8)
    # 3 Mo on day 0 is 4.00 % (decimal 0.040); the 7 Yr is missing on day 3.
    assert small_market.yields[0, 0] == pytest.approx(4.0, abs=1e-12)
    assert math.isnan(small_market.yields[3, UNIVERSE.index(TENORS["7 Yr"])])
    assert small_market.method == "MonotoneConvex"


def test_last_row_is_unknown(small_market: MarketHistory) -> None:
    for name in ("total", "carry_roll", "rates", "dv01"):
        array = getattr(small_market, name)
        assert np.isnan(array[-1]).all(), name
        assert not np.isnan(array[:-1]).all(axis=1).any(), name
    assert math.isnan(small_market.funding[-1])
    assert not np.isnan(small_market.funding[:-1]).any()
    assert not np.isnan(small_market.yields[-1]).any()


def test_row_is_the_return_to_the_next_close(
    small_days: Sequence[TreasuryDay], small_market: MarketHistory
) -> None:
    for d in range(5):
        expected = day_returns(small_days[d], small_days[d + 1])
        np.testing.assert_allclose(small_market.total[d], expected.total, rtol=0, atol=1e-12)
        np.testing.assert_allclose(small_market.rates[d], expected.rates, rtol=0, atol=1e-12)
        assert small_market.funding[d] == pytest.approx(expected.funding, abs=1e-15)


def test_total_is_carry_plus_rates(small_market: MarketHistory) -> None:
    body = slice(0, -1)
    both = small_market.carry_roll[body] + small_market.rates[body]
    np.testing.assert_allclose(small_market.total[body], both, rtol=0, atol=1e-14)


def test_one_missing_tenor_leaves_other_columns_finite(small_market: MarketHistory) -> None:
    seven = UNIVERSE.index(TENORS["7 Yr"])
    # Day 3 lacks the 7 Yr: it is the start of row 3 and the end of row 2.
    for row in (2, 3):
        for name in ("total", "carry_roll", "rates", "dv01"):
            values = getattr(small_market, name)[row]
            assert math.isnan(values[seven]), (name, row)
            others = np.delete(values, seven)
            assert np.isfinite(others).all(), (name, row)
    assert np.isfinite(small_market.total[[0, 1, 4], seven]).all()


@pytest.mark.parametrize("k", [2, 5])
def test_extend_equals_build(
    small_days: Sequence[TreasuryDay],
    small_market: MarketHistory,
    assert_same: SameHistory,
    k: int,
) -> None:
    extended = extend_history(build_history(small_days[:k]), small_days[k:])
    assert_same(extended, small_market)


def test_extend_in_two_steps_equals_build(
    small_days: Sequence[TreasuryDay], small_market: MarketHistory, assert_same: SameHistory
) -> None:
    step = extend_history(build_history(small_days[:2]), small_days[2:3])
    assert_same(extend_history(step, small_days[3:]), small_market)


def test_extend_with_nothing_changes_nothing(
    small_market: MarketHistory, assert_same: SameHistory
) -> None:
    assert_same(extend_history(small_market, ()), small_market)


def test_extend_rejects_overlap(small_days: Sequence[TreasuryDay]) -> None:
    history = build_history(small_days[:4])
    with pytest.raises(ValueError, match=r"2026-12-10.*2026-12-10|overlap"):
        extend_history(history, small_days[3:])
    with pytest.raises(ValueError, match="overlap"):
        extend_history(history, small_days[2:])


def test_extend_rejects_going_back_in_time(small_days: Sequence[TreasuryDay]) -> None:
    history = build_history(small_days[2:5])
    with pytest.raises(ValueError, match="2026-12-07"):
        extend_history(history, small_days[:2])


def test_build_rejects_unordered_or_repeated_days(small_days: Sequence[TreasuryDay]) -> None:
    with pytest.raises(ValueError, match="2026-12-08"):
        build_history((small_days[1], small_days[0]))
    with pytest.raises(ValueError, match="2026-12-08"):
        build_history((small_days[1], small_days[1]))
    with pytest.raises(ValueError, match="no days"):
        build_history(())


def test_extra_tenors_do_not_change_a_row(
    small_days: Sequence[TreasuryDay], assert_same: SameHistory
) -> None:
    twenty = TENORS["20 Yr"]
    with_extra = tuple(
        TreasuryDay(day=d.day, yields={**d.yields, twenty: 0.047 + 0.001 * i})
        for i, d in enumerate(small_days)
    )
    assert_same(build_history(with_extra), build_history(small_days))
    # also when only some days carry the extra pillar, through extend_history
    mixed = (*small_days[:3], *with_extra[3:])
    assert_same(extend_history(build_history(small_days[:2]), mixed[2:]), build_history(small_days))


def test_flat_unchanged_curve_has_no_rate_return() -> None:
    flat = tuple(
        TreasuryDay(day=date(2026, 12, 7 + i), yields=dict.fromkeys(UNIVERSE, 0.045))
        for i in range(3)
    )
    history = build_history(flat)
    assert (history.rates[:-1] == 0.0).all()
    np.testing.assert_array_equal(history.total[:-1], history.carry_roll[:-1])


def _holiday(day: date) -> TreasuryDay:
    """Return a row the Treasury lists with no yield at all (for example Columbus Day)."""
    return TreasuryDay(day=day, yields={})


def test_day_without_universe_yields_is_dropped(
    small_days: Sequence[TreasuryDay], assert_same: SameHistory
) -> None:
    empty = _holiday(date(2026, 12, 9))  # a date between days 1 and 2
    only_extra = TreasuryDay(day=date(2026, 12, 9), yields={TENORS["20 Yr"]: 0.047})
    with_gap = (small_days[0], small_days[1], empty, *small_days[2:])
    without = (small_days[0], small_days[1], *small_days[2:])
    assert_same(build_history(with_gap), build_history(without))
    assert_same(
        build_history((small_days[0], small_days[1], only_extra, *small_days[2:])),
        build_history(without),
    )


def test_extend_drops_empty_days(
    small_days: Sequence[TreasuryDay], small_market: MarketHistory, assert_same: SameHistory
) -> None:
    newer = (*small_days[3:5], _holiday(date(2026, 12, 12)), small_days[5])
    extended = extend_history(build_history(small_days[:3]), newer)
    assert_same(extended, small_market)
    assert_same(extend_history(small_market, (_holiday(date(2026, 12, 15)),)), small_market)
    # a run that is only empty days has nothing to build
    with pytest.raises(ValueError, match="no days"):
        build_history((_holiday(date(2026, 12, 7)),))


_THREE_MONTH = TENORS["3 Mo"]


def _without_three_month(days: Sequence[TreasuryDay], drop: set[int]) -> tuple[TreasuryDay, ...]:
    """Return ``days`` with the 3 Mo yield removed on the days at the indices in ``drop``."""
    return tuple(
        TreasuryDay(day=d.day, yields={t: y for t, y in d.yields.items() if t != _THREE_MONTH})
        if i in drop
        else d
        for i, d in enumerate(days)
    )


def test_missing_three_month_carries_the_last_rate_forward(
    small_days: Sequence[TreasuryDay],
) -> None:
    """Days 2 and 3 have no 3 Mo yield: their cash leg is day 1's rate over their own gap.

    Day 1 is 2026-12-08 (rate y1); day 2 -> 3 is one calendar day, day 3 (Thursday 12-10)
    -> day 4 (Friday 12-11) one day as well, so both legs are ``y1 / 365``. Day 4 has its
    own 3 Mo again: ``y4 * 3 / 365`` to Monday 12-14.
    """
    history = build_history(_without_three_month(small_days, {2, 3}))
    y1 = small_days[1].yields[_THREE_MONTH]
    y4 = small_days[4].yields[_THREE_MONTH]
    assert history.funding[2] == pytest.approx(y1 / 365, rel=1e-14)
    assert history.funding[3] == pytest.approx(y1 / 365, rel=1e-14)
    assert history.funding[4] == pytest.approx(y4 * 3 / 365, rel=1e-14)
    assert math.isnan(history.funding[-1])


def test_missing_three_month_at_the_start_stays_nan(small_days: Sequence[TreasuryDay]) -> None:
    history = build_history(_without_three_month(small_days, {0}))
    assert math.isnan(history.funding[0])
    y1 = small_days[1].yields[_THREE_MONTH]
    assert history.funding[1] == pytest.approx(y1 / 365, rel=1e-14)


@pytest.mark.parametrize("k", [3, 4])
def test_extend_carries_the_rate_across_the_join(
    small_days: Sequence[TreasuryDay], assert_same: SameHistory, k: int
) -> None:
    """The rate carried into the newer days comes from the stored history (day 1 here)."""
    days = _without_three_month(small_days, {2, 3})
    assert_same(extend_history(build_history(days[:k]), days[k:]), build_history(days))
