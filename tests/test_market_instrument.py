"""The constant-maturity note a day issues: its dates and coupons, by the Treasury's rules."""

import calendar
from datetime import date, timedelta

import pytest
from bondlab.data.treasury import TENORS, Tenor
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.pricing.curve_pricing import remaining_leg

from backtestlab.market import par_instrument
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
def test_note_pays_equal_half_coupons_after_its_first(tenor: Tenor) -> None:
    """Every issue day of 2023 and 2024: each coupon but the first is exactly ``100 * c/2``.

    31 CFR 356 Appendix B: a regular half-year pays ``c/2`` whatever its number of days.
    On bondlab's own construction (``us_treasury(maturity_date=maturity_from(issue))``) a
    note issued 2023-08-30 and maturing 2024-08-30 pays ``100 * c/2 * (1 + 1/184)`` on
    2024-02-29, because bondlab treats a period ending on a month end as a stub against
    the end-of-month quasi-period: defect D1.
    """
    years = tenor.months // 12
    half = 100.0 * RATE / 2.0
    for issue in ISSUE_DAYS:
        *coupons, principal = remaining_leg(par_instrument(tenor, issue, RATE), issue).flows
        assert principal.amount == 100.0, issue
        assert len(coupons) == 2 * years, issue
        for flow in coupons[1:]:
            assert abs(flow.amount - half) <= 1e-12, (issue, flow)


@pytest.mark.parametrize("tenor", NOTES, ids=lambda t: t.label)
def test_note_dates_and_first_coupon_follow_the_issue_day(tenor: Tenor) -> None:
    """The note's dates and first coupon, by the issue day of the month ``d``.

    Issued on day ``d <= 27`` the note pays on day ``d`` every six months and matures on day
    ``d``, ``T`` years on; its first coupon is ``100 * c/2``. Issued from the 28th on it
    pays on month ends and matures on the last day of the issue month ``T`` years on; its
    first coupon is the half coupon plus ``k`` days pro rata over the quasi-period they
    fall in (ICMA Rule 251), ``k`` the days from issue to the month end and ``N`` the days
    from the month end six months before to that month end: ``100 * c/2 * (1 + k/N)``.
    """
    years = tenor.months // 12
    half = 100.0 * RATE / 2.0
    for issue in ISSUE_DAYS:
        bond = par_instrument(tenor, issue, RATE)
        assert isinstance(bond, FixedRateBond)
        if issue.day <= 27:
            ends = [
                date(
                    issue.year + (issue.month - 1 + 6 * k) // 12,
                    (issue.month - 1 + 6 * k) % 12 + 1,
                    issue.day,
                )
                for k in range(1, 2 * years + 1)
            ]
            first = half
        else:
            ends = [_month_end(issue.year, issue.month + 6 * k) for k in range(1, 2 * years + 1)]
            month_end = _month_end(issue.year, issue.month)
            extra = (month_end - issue).days
            quasi = (month_end - _month_end(issue.year, issue.month - 6)).days
            first = half * (1.0 + extra / quasi)
        assert bond.schedule.periods[0].accrual_start == issue, issue
        assert [p.accrual_end for p in bond.schedule.periods] == ends, issue
        first_flow = remaining_leg(bond, issue).flows[0]
        assert abs(first_flow.amount - first) <= 1e-12, (issue, first_flow)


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
