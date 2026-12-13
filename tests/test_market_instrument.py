"""The constant-maturity note a day issues: its dates and coupons, by the Treasury's rules."""

import calendar
from datetime import date, timedelta

import pytest
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.data.treasury import TENORS, Tenor, TreasuryDay
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import dirty_price_from_curve, remaining_leg

from backtestlab.market import par_curve, par_instrument
from backtestlab.universe import UNIVERSE

NOTES = tuple(t for t in UNIVERSE if not t.is_bill)
RATE = 0.05


def _month_end(year: int, month: int) -> date:
    """Return the last day of ``month`` (1-based, may run past 12 or below 1) of ``year``."""
    year, month = year + (month - 1) // 12, (month - 1) % 12 + 1
    return date(year, month, calendar.monthrange(year, month)[1])


def _every_day(first: date, last: date) -> list[date]:
    return [first + timedelta(days=k) for k in range((last - first).days + 1)]


ISSUE_DAYS = _every_day(date(2023, 1, 1), date(2024, 12, 31))  # a common and a leap year


@pytest.mark.parametrize("tenor", NOTES, ids=lambda t: t.label)
def test_note_pays_equal_half_coupons_between_its_first_and_last(tenor: Tenor) -> None:
    """Every issue day of 2023 and 2024: each coupon but the first and last is ``100 * c/2``.

    31 CFR 356 Appendix B: a regular half-year pays ``c/2`` whatever its number of days.
    On bondlab's own construction (``us_treasury(maturity_date=maturity_from(issue))``) a
    note issued 2023-03-30 and maturing 2025-03-30 pays ``100 * c/2 * (1 + 1/183)`` on
    2024-09-30, because bondlab treats a period ending on a month end as a stub against
    the end-of-month quasi-period: defect D1. The first (long) and last (short) coupons
    are checked in closed form by the next test.
    """
    years = tenor.months // 12
    half = 100.0 * RATE / 2.0
    for issue in ISSUE_DAYS:
        *coupons, principal = remaining_leg(par_instrument(tenor, issue, RATE), issue).flows
        assert principal.amount == 100.0, issue
        assert principal.payment_date == tenor.maturity_from(issue), issue
        assert len(coupons) == 2 * years, issue
        for flow in coupons[1:-1]:
            assert abs(flow.amount - half) <= 1e-12, (issue, flow)


@pytest.mark.parametrize("tenor", NOTES, ids=lambda t: t.label)
def test_note_dates_and_stub_coupons_follow_the_issue_day(tenor: Tenor) -> None:
    """The note's dates and its first and last coupons, by the issue day of the month ``d``.

    Every note matures on the exact tenor ``M = tenor.maturity_from(issue)``. Issued on
    day ``d <= 27`` it pays on day ``d`` every six months, ``100 * c/2`` each time. Issued
    from the 28th on it pays on month ends (the last day of every sixth month from issue)
    and then at ``M``. With ``N`` the days of the month-end half-year a stub falls in
    (ICMA Rule 251, pro rata over the notional period):

    * first coupon ``100 * c/2 * (1 + k/N)``, ``k`` the days from issue to its month end;
    * last coupon ``100 * c/2 * (M - s)/N``, ``s`` the last month end six months before
      ``M``'s month end (``(M - s)/N = 1`` when ``M`` is a month end).
    """
    years = tenor.months // 12
    half = 100.0 * RATE / 2.0
    for issue in ISSUE_DAYS:
        bond = par_instrument(tenor, issue, RATE)
        assert isinstance(bond, FixedRateBond)
        maturity = tenor.maturity_from(issue)
        if issue.day <= 27:
            ends = [
                date(
                    issue.year + (issue.month - 1 + 6 * k) // 12,
                    (issue.month - 1 + 6 * k) % 12 + 1,
                    issue.day,
                )
                for k in range(1, 2 * years + 1)
            ]
            first = last = half
        else:
            ends = [_month_end(issue.year, issue.month + 6 * k) for k in range(1, 2 * years)]
            ends.append(maturity)
            month_end = _month_end(issue.year, issue.month)
            extra = (month_end - issue).days
            quasi = (month_end - _month_end(issue.year, issue.month - 6)).days
            first = half * (1.0 + extra / quasi)
            start = _month_end(maturity.year, maturity.month - 6)
            notional = (_month_end(maturity.year, maturity.month) - start).days
            last = half * (maturity - start).days / notional
        assert bond.schedule.periods[0].accrual_start == issue, issue
        assert [p.accrual_end for p in bond.schedule.periods] == ends, issue
        *coupons, _ = remaining_leg(bond, issue).flows
        assert abs(coupons[0].amount - first) <= 1e-12, (issue, coupons[0])
        assert abs(coupons[-1].amount - last) <= 1e-12, (issue, coupons[-1])


# A steep, low 2012-like par curve on four pillars (fewer pillars, cheaper bootstraps).
SLOPED = {"6 Mo": 0.0012, "2 Yr": 0.0027, "5 Yr": 0.0075, "10 Yr": 0.018}


def test_sloped_unchanged_curve_rolls_down_evenly_through_month_ends() -> None:
    """Carry per day through every 2012 month end stays at the month's ordinary-day value.

    The curve is fixed and upward-sloping, so a par note's carry per calendar day is its
    coupon accrual plus a steady roll-down, both close to the value on an ordinary day
    (here 15th -> 16th). Defect D1's first fix put the pillars at month ends from the 28th
    on: on 27 -> 28 they jumped 3-4 days (3-4 days of roll-down in one: a spike) and on
    28 -> 31 they did not move (no roll-down: a trough). With the exact tenor the pillars
    move one day a day. Carry is ``P(t+1)/P(t) - 1`` of today's note on the unchanged
    curve dated each day, as ``day_returns`` prices ``carry_roll``.

    Band, in days of accrual ``a1 = y/365``, for a ``T``-year note at yield ``y``:
    ``0.05 + 6 (1 - (1 + y/2)**(-2T))``. ``0.05`` covers compounding and ACT/ACT, as in
    ``test_flat_unchanged_curve_earns_its_yield_across_month_ends``; each of the two days
    compared can be off by business-day lateness, at most 3 days on the coupons' share of
    the price, ``1 - (1 + y/2)**(-2T)``, hence 6. February adds the leap terms:

    * 27 -> 28: one day of coupon (``+1``), as in the flat test: the two notes' lives hold
      a different number of Feb 29s for the same coupons;
    * 28 -> 29 (2012 is a leap year): Feb 28 and Feb 29 plus ``T`` years are the same
      day (``maturity_from`` clamps to Feb 28), so the pillar does not move and the carry
      is the plain accrual, 1, within the band.

    The first fix's spike is 3 extra days of roll-down and its trough minus one: it fails
    here in every month but February 2012 (where the 28th is one day from the month end
    and the 27th's band is a day wider), e.g. January 2012, 2 Yr: 5.45 days of accrual
    on 27 -> 28 and 0.99 on 28 -> 31 against 2.11 on an ordinary day (the band is 0.08 at
    2 Yr, 0.27 at 5 Yr, 1.0 at 10 Yr).
    """
    yields = {TENORS[label]: y for label, y in SLOPED.items()}
    curves: dict[date, DiscountCurve] = {}

    def carry_per_day(tenor: Tenor, today: date, tomorrow: date) -> float:
        for day in (today, tomorrow):
            if day not in curves:
                curves[day] = par_curve(TreasuryDay(day=day, yields=yields))
        note = par_instrument(tenor, today, yields[tenor])
        p0 = dirty_price_from_curve(note, curves[today], today)
        p1 = dirty_price_from_curve(note, curves[tomorrow], tomorrow)
        return (p1 / p0 - 1.0) / (tomorrow - today).days / (yields[tenor] / 365.0)

    failures = []
    for month in range(1, 13):
        for tenor in (t for t in yields if not t.is_bill):
            y, years = yields[tenor], tenor.months // 12
            band = 0.05 + 6.0 * (1.0 - (1.0 + y / 2.0) ** (-2 * years))
            ordinary = carry_per_day(tenor, date(2012, month, 15), date(2012, month, 16))
            today = date(2012, month, 25)
            while today.month == month:
                tomorrow = today + timedelta(days=1)
                carry = carry_per_day(tenor, today, tomorrow)
                if month == 2 and today.day == 28:
                    expected, allowed = 1.0, band
                elif month == 2 and today.day == 27:
                    expected, allowed = ordinary, band + 1.0
                else:
                    expected, allowed = ordinary, band
                if not abs(carry - expected) <= allowed:
                    failures.append((today, tenor.label, round(carry, 2), round(expected, 2)))
                today = tomorrow
    assert not failures, failures


def test_bill_matures_a_tenor_later() -> None:
    three_months = TENORS["3 Mo"]
    bill = par_instrument(three_months, date(2024, 11, 30), RATE)
    assert [f.payment_date for f in remaining_leg(bill, date(2024, 11, 30)).flows] == [
        date(2025, 2, 28)
    ]


def test_note_of_a_broken_half_year_is_refused() -> None:
    nine_months = Tenor("9 Mo", 9, 0)
    with pytest.raises(ValueError, match="9 Mo"):
        par_instrument(nine_months, date(2024, 1, 10), RATE)
