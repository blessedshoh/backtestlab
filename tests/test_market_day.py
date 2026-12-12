"""One day's constant-maturity returns, on hand-built Treasury days (no files).

Every test takes ``impl``, the module whose ``day_returns`` is checked: the engine's
``backtestlab.market`` here, your ``exercises/returns.py`` in ``exercises/test_returns.py``.
"""

import math
from datetime import date
from typing import Protocol

import numpy as np
import pytest
from bondlab.data.treasury import Tenor, TreasuryDay
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import remaining_leg

from backtestlab.market import DayReturns
from backtestlab.universe import UNIVERSE

FRIDAY = date(2026, 12, 11)
MONDAY = date(2026, 12, 14)
TUESDAY = date(2026, 12, 15)
BASE = (0.040, 0.041, 0.042, 0.043, 0.0435, 0.044, 0.0445, 0.045)


class MarketImpl(Protocol):
    """What these tests need from ``impl``."""

    def day_returns(self, today: TreasuryDay, tomorrow: TreasuryDay) -> DayReturns: ...


def _day(day: date, levels: tuple[float, ...], drop: tuple[Tenor, ...] = ()) -> TreasuryDay:
    return TreasuryDay(
        day=day, yields={t: y for t, y in zip(UNIVERSE, levels, strict=True) if t not in drop}
    )


def test_unchanged_curve_has_no_rate_return(impl: MarketImpl) -> None:
    result = impl.day_returns(_day(MONDAY, BASE), _day(TUESDAY, BASE))
    assert result.rates == (0.0,) * len(UNIVERSE)
    assert result.total == result.carry_roll


def test_parts_add_up(impl: MarketImpl) -> None:
    rng = np.random.default_rng(7)
    shifted = tuple(float(y + s) for y, s in zip(BASE, rng.normal(0.0, 5e-4, 8), strict=True))
    result = impl.day_returns(_day(MONDAY, BASE), _day(TUESDAY, shifted))
    for total, carry, rates in zip(result.total, result.carry_roll, result.rates, strict=True):
        assert abs(total - (carry + rates)) <= 1e-15
    assert any(abs(r) > 1e-6 for r in result.rates)


def test_parallel_rise_loses_about_dv01_per_bp(impl: MarketImpl) -> None:
    """A +1 bp rise in every par yield loses DV01 per bp, scaled by the par/zero basis.

    ``dv01`` is the price change per 1 bp of *continuous zero rate*, but the shift here is
    1 bp of *semiannual par yield*. On a flat curve ``y = 2(exp(z/2) - 1)``, so
    ``dz = dy / (1 + y/2)``: for a 4-5% curve a 1 bp par rise is about 0.979 bp of zero
    rise, a 2.1% effect that alone would break the brief's 2% bound at the 1 Yr point
    (observed 2.3%). The expected return is therefore ``-dv01 / (1 + y/2)``, within 1%
    (curvature, bills read as simple rates, and convexity are the residual).
    """
    up = tuple(y + 1e-4 for y in BASE)
    result = impl.day_returns(_day(MONDAY, BASE), _day(TUESDAY, up))
    for tenor, rates, dv01 in zip(UNIVERSE, result.rates, result.dv01, strict=True):
        if tenor.is_bill:
            continue
        assert dv01 > 0.0
        expected = -dv01 / (1.0 + BASE[UNIVERSE.index(tenor)] / 2.0)
        assert abs(rates - expected) <= 0.01 * dv01, tenor.label


def test_par_bond_carries_its_coupon_over_a_weekend(impl: MarketImpl) -> None:
    """A par note on a flat 5% curve earns its coupon accrual, and flat means no roll-down.

    The brief's naive value ``0.05 * 3/365`` (4.110e-4) is not achievable to 5e-6: the
    measured carry is about 3.99e-4. The cause is the business-day convention, not the
    accrual. ``curve_same`` is the unchanged flat curve re-dated to Monday, so its pillars
    are Monday-issued par notes, whose coupon dates fall on the 14th (adjusted Following,
    SIFMA), while Friday's note pays on the 11th (adjusted). The Monday twin prices at
    exactly 100 on that curve, so Friday's note is worth, flow by flow,
    ``pv_k * (exp(z * shift_k / 365) - 1)`` more, where ``shift_k`` is the number of days
    its flow is earlier than the twin's (1 to 5 days, not always 3) and ``z = 2 ln 1.025``
    is the flat continuous rate of a 5% semiannual par curve; ``pv_k = c_k / 1.025**k``.
    Summing gives 3.996e-4 (the figure to 1e-6 is used here). Flat curve: no roll-down.
    """
    flat = (0.05,) * 8
    result = impl.day_returns(_day(FRIDAY, flat), _day(MONDAY, flat))
    ten_year = UNIVERSE.index(next(t for t in UNIVERSE if t.label == "10 Yr"))
    friday = FixedRateBond.us_treasury(
        issue_date=FRIDAY, maturity_date=date(2036, 12, 11), coupon_rate=0.05
    )
    twin = FixedRateBond.us_treasury(
        issue_date=MONDAY, maturity_date=date(2036, 12, 14), coupon_rate=0.05
    )
    z = 2.0 * math.log(1.025)
    expected = 0.0
    for k, (mine, theirs) in enumerate(
        zip(remaining_leg(friday, MONDAY).flows, remaining_leg(twin, MONDAY).flows, strict=True),
        start=1,
    ):
        shift = (theirs.payment_date - mine.payment_date).days
        expected += mine.amount / 1.025 ** min(k, 20) * (math.exp(z * shift / 365) - 1.0)
    expected /= 100.0
    assert abs(expected - 0.05 * 3 / 365) < 2e-5  # same order as the naive figure
    assert abs(result.carry_roll[ten_year] - expected) <= 1e-6
    assert abs(result.funding - 0.05 * 3 / 365) <= 1e-15


def test_missing_tenor_is_nan_and_others_are_not(impl: MarketImpl) -> None:
    seven = next(t for t in UNIVERSE if t.label == "7 Yr")
    result = impl.day_returns(_day(MONDAY, BASE, drop=(seven,)), _day(TUESDAY, BASE))
    index = UNIVERSE.index(seven)
    for series in (result.total, result.carry_roll, result.rates, result.dv01):
        assert math.isnan(series[index])
        assert all(not math.isnan(v) for i, v in enumerate(series) if i != index)


@pytest.mark.edge
def test_tomorrow_must_be_after_today(impl: MarketImpl) -> None:
    with pytest.raises(ValueError, match="2026-12-15"):
        impl.day_returns(_day(TUESDAY, BASE), _day(MONDAY, BASE))
    with pytest.raises(ValueError, match="must be after"):
        impl.day_returns(_day(MONDAY, BASE), _day(MONDAY, BASE))


def test_funding_is_nan_without_the_three_month_yield_today(impl: MarketImpl) -> None:
    three_month = next(t for t in UNIVERSE if t.label == "3 Mo")
    result = impl.day_returns(_day(MONDAY, BASE, drop=(three_month,)), _day(TUESDAY, BASE))
    assert math.isnan(result.funding)
    assert math.isnan(result.total[0])
    assert all(not math.isnan(v) for v in result.total[1:])


def test_tenor_missing_tomorrow_only_is_nan_in_that_column_alone(impl: MarketImpl) -> None:
    five = next(t for t in UNIVERSE if t.label == "5 Yr")
    result = impl.day_returns(_day(MONDAY, BASE), _day(TUESDAY, BASE, drop=(five,)))
    index = UNIVERSE.index(five)
    for series in (result.total, result.carry_roll, result.rates, result.dv01):
        assert math.isnan(series[index])
        assert all(not math.isnan(v) for i, v in enumerate(series) if i != index)
    assert not math.isnan(result.funding)


def test_bill_dv01_is_positive(impl: MarketImpl) -> None:
    result = impl.day_returns(_day(MONDAY, BASE), _day(TUESDAY, BASE))
    for tenor, dv01 in zip(UNIVERSE, result.dv01, strict=True):
        if tenor.is_bill:
            assert dv01 > 0.0, tenor.label


@pytest.mark.edge
def test_unsound_rolled_curve_gives_nan_not_garbage(impl: MarketImpl) -> None:
    """1990-03-01 -> 03-02 (Treasury data) makes bondlab's MonotoneConvex misbehave.

    The 3 Yr and 5 Yr par yields are both 8.53 %, so the node forward minus the discrete
    forward on the last interval is -1.4e-17 instead of exactly 0. bondlab then picks
    Hagan-West region 4 with ``eta = g1 / (g1 + g0)`` rounding to exactly 1, and divides
    by ``(1 - eta)**2 = 0`` (``RuntimeWarning: invalid value`` in ``interpolation.py``).
    The re-dated curve then prices the 7 Yr and 10 Yr notes at about 10 times par, so
    their carry would be +378 % and +861 %, with an equal and opposite rates return.
    Those cells must be ``nan``; ``total`` (curves of the two real days) stays valid.
    """
    day_1 = _day(date(1990, 3, 1), (0.0808, 0.0819, 0.0821, 0.0853, 0.0853, 0.0853, 0.0862, 0.0859))
    day_2 = _day(date(1990, 3, 2), (0.0802, 0.0817, 0.0822, 0.0848, 0.0850, 0.0850, 0.0857, 0.0854))
    result = impl.day_returns(day_1, day_2)  # a RuntimeWarning would fail the test
    bad = {UNIVERSE.index(t) for t in UNIVERSE if t.label in ("7 Yr", "10 Yr")}
    for i in range(len(UNIVERSE)):
        assert math.isfinite(result.total[i]), i
        assert abs(result.total[i]) < 0.02, i
        assert math.isfinite(result.dv01[i]), i
        assert result.dv01[i] > 0.0, i
        if i in bad:
            assert math.isnan(result.carry_roll[i]), i
            assert math.isnan(result.rates[i]), i
        else:
            assert abs(result.carry_roll[i]) < 0.001, i
            assert math.isfinite(result.rates[i]), i
