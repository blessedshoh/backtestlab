"""One day's constant-maturity returns, on hand-built Treasury days (no files).

Every test takes ``impl``, the module whose ``day_returns`` is checked: the engine's
``backtestlab.market`` here, your ``exercises/returns.py`` in ``exercises/test_returns.py``.
"""

import calendar
import math
from datetime import date, timedelta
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


def _percent_day(day: date, percents: tuple[float, ...]) -> TreasuryDay:
    """Build a day of Treasury par yields given in percent, as the history stores them."""
    return _day(day, tuple(p / 100.0 for p in percents))


# Treasury par yields, percent, 3 Mo ... 10 Yr (Daily Treasury Par Yield Curve Rates, 1990).
AUG_30_1990 = (7.70, 7.80, 7.83, 8.12, 8.31, 8.52, 8.77, 8.86)
AUG_31_1990 = (7.63, 7.74, 7.76, 8.07, 8.26, 8.50, 8.77, 8.86)
OCT_29_1990 = (7.38, 7.48, 7.48, 7.82, 8.01, 8.27, 8.54, 8.70)
OCT_30_1990 = (7.37, 7.51, 7.48, 7.79, 8.02, 8.28, 8.56, 8.70)
SIX_MONTH = UNIVERSE.index(next(t for t in UNIVERSE if t.label == "6 Mo"))


@pytest.mark.edge
@pytest.mark.parametrize(
    ("today", "tomorrow", "label", "years", "bill_days", "last_days"),
    [
        # 1990-08-30 -> 08-31: the 08-30 note has a long first coupon to 1991-02-28 (one
        # day more than the 08-31 note's) and a short last one, 2000-02-29 to 08-30.
        ((date(1990, 8, 30), AUG_30_1990), (date(1990, 8, 31), AUG_31_1990), "10 Yr", 10, 181, 183),
        ((date(1990, 8, 30), AUG_30_1990), (date(1990, 8, 31), AUG_31_1990), "7 Yr", 7, 181, 183),
        # 1990-10-29 -> 10-30: first coupons to 1991-04-30 (2 and 1 extra days), last
        # periods 2000-04-30 to 10-29 and to 10-30.
        (
            (date(1990, 10, 29), OCT_29_1990),
            (date(1990, 10, 30), OCT_30_1990),
            "10 Yr",
            10,
            182,
            182,
        ),
    ],
)
def test_month_end_note_with_unchanged_yield_earns_about_a_day_of_coupon(
    impl: MarketImpl,
    today: tuple[date, tuple[float, ...]],
    tomorrow: tuple[date, tuple[float, ...]],
    label: str,
    years: int,
    bill_days: int,
    last_days: int,
) -> None:
    """Defect D1, the brief's examples: the note's yield is unchanged, so it earns accrual.

    Hand derivation, per 100 face, ``c`` the unchanged coupon in percent. Both days' notes
    mature on the exact tenor (today's one day earlier) and pay on the same month ends in
    between; every half-year coupon between the stubs is ``c/2`` on both. They differ in:

    * the long first coupon: today's has one more day, ``c / (2 * 184)`` (the quasi-period
      from the end of February or April to the end of August or October has 184 days),
      paid on the 6 Mo bill's maturity from tomorrow, a pillar with discount factor
      ``D6 = 1 / (1 + y6 * bill_days / 365)``: ``A = c / 368 * D6``;
    * the short last coupon and redemption: today's ``100 + L`` with
      ``L = c/2 * last_days / 184`` one day before tomorrow's ``100 + L + c/368``. With
      ``DF`` the discount factor to tomorrow's maturity and ``f`` the forward rate over
      that last day, the difference is ``B = DF * ((100 + L)(exp(f/365) - 1) - c/368)``.

    Today's note is a pillar of today's curve, so ``P0 = 100``; tomorrow's is one of
    tomorrow's, at 100. So ``total = (A + B) / 100``. ``B`` is a near-cancellation (a day
    of forward on the price against a day of coupon) and is bracketed, not computed: the
    7 Yr and 10 Yr par yields of these days are within 0.2 percentage points, so ``f`` is
    within 1 point of the zero rate ``z = 2 ln(1 + c/200)``, and ``DF`` within 10 % of the
    flat-curve ``(1 + c/200) ** (-2 * years)``. The bracket is about 10 % of ``A`` wide; the
    old code gave 0.00182 (10 Yr, 8.86 %) and -0.00135 for 1990-10-29, far outside.

    ``carry_roll`` is the same with today's yields re-dated, so today's 6 Mo yield in
    ``A`` (the long end is the same: the yield is unchanged).
    """
    index = UNIVERSE.index(next(t for t in UNIVERSE if t.label == label))
    coupon = today[1][index]
    assert tomorrow[1][index] == coupon  # the yield is unchanged
    result = impl.day_returns(_percent_day(*today), _percent_day(*tomorrow))
    last = coupon / 2.0 * last_days / 184.0
    zero = 2.0 * math.log(1.0 + coupon / 200.0)
    flat = (1.0 + coupon / 200.0) ** (-2 * years)
    corners = [
        df * ((100.0 + last) * (math.exp(f / 365.0) - 1.0) - coupon / 368.0)
        for f in (zero - 0.01, zero + 0.01)
        for df in (0.9 * flat, 1.1 * flat)
    ]
    for value, six_month in (
        (result.total[index], tomorrow[1][SIX_MONTH]),
        (result.carry_roll[index], today[1][SIX_MONTH]),
    ):
        first = coupon / 368.0 / (1.0 + six_month / 100.0 * bill_days / 365.0)
        assert (first + min(corners)) / 100.0 <= value <= (first + max(corners)) / 100.0


def _around_month_ends() -> list[tuple[date, date]]:
    """Calendar-day pairs around every month end of 2024 and February 2023.

    Each month gives 27th -> 28th (where a note moves to the month-end cycle), the day
    before its last day -> the last day, and the last day -> the 1st. 2024 is a leap year
    (Feb 28 -> 29 -> Mar 1); February 2023 adds Feb 27 -> 28 -> Mar 1 of a common year.
    August and October 2024 add 28 -> 29 -> 30 (the brief's 1990 days), and three
    Friday -> Monday (or Tuesday) gaps cross a month end. About 0.6 s a pair (two curves:
    with unchanged yields ``day_returns`` reuses tomorrow's curve as the re-dated one).
    """
    pairs: set[tuple[date, date]] = set()
    for year, month in [(2023, 2), *((2024, m) for m in range(1, 13))]:
        last = date(year, month, calendar.monthrange(year, month)[1])
        pairs |= {
            (date(year, month, 27), date(year, month, 28)),
            (last - timedelta(days=1), last),
            (last, last + timedelta(days=1)),
        }
    for month in (8, 10):
        pairs |= {(date(2024, month, d), date(2024, month, d + 1)) for d in (28, 29)}
    pairs |= {
        (date(2024, 5, 31), date(2024, 6, 3)),  # Friday month end -> Monday
        (date(2024, 8, 30), date(2024, 9, 3)),  # Friday 30th -> Tuesday after Labor Day
        (date(2024, 11, 29), date(2024, 12, 2)),  # Friday 29th of a 30-day month -> Monday
    }
    return sorted(pairs)


def _flat_tolerance(tenor: Tenor, days: int, *, february: bool) -> float:
    """Return the bound of ``test_flat_unchanged_curve_earns_its_yield_across_month_ends``.

    In units of one day of accrual, ``y / 365``. Derived in that test's docstring.
    """
    coupons = 0.0 if tenor.is_bill else 1.0 - 1.025 ** (-2 * tenor.months / 12)
    return 0.05 * days + 3.0 * coupons + (1.0 if february and not tenor.is_bill else 0.0)


@pytest.mark.edge
def test_flat_unchanged_curve_earns_its_yield_across_month_ends(impl: MarketImpl) -> None:
    """On a flat, unchanged 5 % curve every tenor earns about ``y * days / 365``.

    The curve is 5 % plus 0.1 bp a pillar (5.000 %, 5.001 %, ... 5.007 %): exactly equal
    par yields trip bondlab's MonotoneConvex 0/0 (``_curve_is_sound``) on some days and
    give ``nan``, which would let cells escape the check.

    Tolerance, in days of accrual ``a1 = y/365``; ``n`` is the calendar days held:

    * ``0.05 n``, a share of the accrual itself, which covers: par versus zero
      compounding (on a flat zero curve ``z`` anything returns ``exp(z n/365) - 1``, and a
      5 % semiannual par curve has ``z = 2 ln 1.025 = 4.938 %``, 1.25 % below ``y``; the
      bills, simple ACT/365, sit between); ACT/ACT (ICMA) paying ``c/2`` for 181 to 184
      days (at most ``365/362 - 1 = 0.83 %``); a bill's simple rate (at most
      ``y * 0.5 = 2.5 %`` for the 6 Mo); and the 0.1 bp steps (roll-down at most
      ``9 years duration * 0.4 bp/yr / 365`` a day, 0.7 % of ``a1``).
    * ``3 (1 - 1.025**(-2T))`` for a note of ``T`` years: payment dates roll Following on
      the SIFMA calendar, at most 3 days late (a Friday holiday), and the principal is
      not adjusted. So the held note's and tomorrow's pillar note's coupons are 0 to 3
      days apart in lateness, which moves the note by at most 3 days of ``z`` on the
      coupons' share of the par price, ``1 - DF(T) = 1 - 1.025**(-2T)``.
      (``test_par_bond_carries_its_coupon_over_a_weekend``'s closed form is one case.)
    * ``1`` for a note when today is in February: one note's life may hold a Feb 29 that
      the other's lacks, for the same ``2T`` coupons (ACT/ACT pays ``c/2`` a half-year
      however long), so its coupon per day differs by one day over the life: one day of
      coupon on the price, ``a1``.

    The defect this guards against (bondlab treating a month-end coupon date of a note
    that does not mature on a month end as a long stub) adds one to three days of coupon
    for *every* such coupon date: 0.9 to 7.7 days at 1 to 10 Yr on the old code (e.g.
    2024-05-30 -> 05-31: +0.94, 1.9, 2.7, 4.3, 5.8, 7.7), each well above the bound
    outside February (0.19 at 1 Yr to 1.21 at 10 Yr). On an unchanged curve the re-dated
    curve is tomorrow's, so ``carry_roll`` equals ``total`` and ``rates`` is exactly 0.
    """
    levels = tuple(0.05 + 1e-5 * i for i in range(len(UNIVERSE)))
    failures = []
    for today, tomorrow in _around_month_ends():
        result = impl.day_returns(_day(today, levels), _day(tomorrow, levels))
        days = (tomorrow - today).days
        assert result.rates == (0.0,) * len(UNIVERSE), today
        assert result.carry_roll == result.total, today
        for tenor, y, total in zip(UNIVERSE, levels, result.total, strict=True):
            deviation = (total - y * days / 365) / (y / 365)
            if not abs(deviation) <= _flat_tolerance(tenor, days, february=today.month == 2):
                failures.append((today, tomorrow, tenor.label, round(deviation, 3)))
    assert not failures, failures


@pytest.mark.edge
def test_unsound_rolled_curve_gives_nan_not_garbage(impl: MarketImpl) -> None:
    """1990-03-01 -> 03-02 (Treasury data) makes bondlab's MonotoneConvex misbehave.

    The 3 Yr and 5 Yr par yields are both 8.53 %, so the node forward minus the discrete
    forward on the last interval is -1.4e-17 instead of exactly 0. bondlab then picks
    Hagan-West region 4 with ``eta = g1 / (g1 + g0)`` rounding to exactly 1, and divides
    by ``(1 - eta)**2 = 0`` (numpy's "invalid value" in ``interpolation.py``) while it
    builds the re-dated curve. That curve prices the 7 Yr and 10 Yr notes at about 4.8
    and 9.6 times par, so their carry would be +378 % and +861 %, with an equal and
    opposite rates return; its other prices look plausible but come off the same broken
    fit. A curve that raised a floating-point error while being built or priced is
    unsound for every bond, so every ``carry_roll`` and ``rates`` cell is ``nan``.
    ``total`` and ``dv01`` (the curves of the two real days, which raise nothing) stay
    valid.
    """
    day_1 = _day(date(1990, 3, 1), (0.0808, 0.0819, 0.0821, 0.0853, 0.0853, 0.0853, 0.0862, 0.0859))
    day_2 = _day(date(1990, 3, 2), (0.0802, 0.0817, 0.0822, 0.0848, 0.0850, 0.0850, 0.0857, 0.0854))
    result = impl.day_returns(day_1, day_2)  # a RuntimeWarning would fail the test
    for i in range(len(UNIVERSE)):
        assert math.isfinite(result.total[i]), i
        assert abs(result.total[i]) < 0.02, i
        assert math.isfinite(result.dv01[i]), i
        assert result.dv01[i] > 0.0, i
        assert math.isnan(result.carry_roll[i]), i
        assert math.isnan(result.rates[i]), i


@pytest.mark.edge
def test_numpy_error_handling_is_left_as_it_was(impl: MarketImpl) -> None:
    """Floating-point errors are caught inside ``day_returns`` only, never switched off."""
    day_1 = _day(date(1990, 3, 1), (0.0808, 0.0819, 0.0821, 0.0853, 0.0853, 0.0853, 0.0862, 0.0859))
    day_2 = _day(date(1990, 3, 2), (0.0802, 0.0817, 0.0822, 0.0848, 0.0850, 0.0850, 0.0857, 0.0854))
    before = (np.geterr(), np.geterrcall())
    impl.day_returns(day_1, day_2)
    assert (np.geterr(), np.geterrcall()) == before


@pytest.mark.edge
def test_bill_discounted_above_one_is_nan(impl: MarketImpl) -> None:
    """A curve that discounts a bill's only flow above 1 is unsound (``curve_is_sound``).

    The Treasury publishes no negative par yield; a 3 Mo yield of -0.1 % is used here only
    to produce the symptom of the MonotoneConvex defect on a one-flow bill. The 3 Mo pillar
    is a simple ACT/365 deposit, ``1 / (1 - 0.001 n / 365) > 1`` over its ``n`` days, so
    the bill's one flow is discounted above 1 (about 1.0002), with no floating-point error
    raised. With
    non-negative forwards no discount factor can exceed 1, its value on the curve date, so
    the check starts the factors from 1: a single flow above 1 fails it. The 3 Mo cells
    are ``nan``; the other tenors (first flows six months out, discounted below 1) are not.
    """
    three_month = UNIVERSE.index(next(t for t in UNIVERSE if t.label == "3 Mo"))
    levels = (-0.001, *BASE[1:])
    result = impl.day_returns(_day(MONDAY, levels), _day(TUESDAY, levels))
    for series in (result.total, result.carry_roll, result.rates, result.dv01):
        assert math.isnan(series[three_month])
        assert all(math.isfinite(v) for i, v in enumerate(series) if i != three_month)
    assert result.funding == pytest.approx(-0.001 / 365, rel=1e-12)
