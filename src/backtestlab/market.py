"""Constant-maturity Treasury returns: one day split into carry-and-roll and rates.

Each universe tenor is a par instrument issued on the day: a bill for six months or
less, a par note otherwise (bondlab's reading of the Treasury's curve). Holding it from
the close of day *t* to the close of day *t+1* is repriced on the discount curves of the
two days.

References
----------
.. [1] Fabozzi, F. J. (ed.), *Handbook of Fixed Income Securities*, 8th ed., chapter on
   return analysis (carry, roll-down and yield-change attribution of a holding-period
   return).
.. [2] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TreasuryDay, treasury_curve
from bondlab.instruments.base import Bond
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.instruments.zero_coupon import treasury_bill
from bondlab.pricing.curve_pricing import dirty_price_from_curve
from bondlab.risk.bump import bond_curve_pricer, curve_dv01

from backtestlab.universe import UNIVERSE

_SCHEME = MonotoneConvex()
_FUNDING_TENOR = UNIVERSE[0]
_DAYS_IN_YEAR = 365


@dataclass(frozen=True, slots=True)
class DayReturns:
    """One day's returns per universe column; a tenor missing on either day is ``nan``.

    ``total = carry_roll + rates``; ``funding`` is the cash return of the day (``nan`` if
    the 3-month yield is missing); ``dv01`` is the positive return per 1 bp of parallel
    curve shift at the start of the day.
    """

    total: tuple[float, ...]
    carry_roll: tuple[float, ...]
    rates: tuple[float, ...]
    funding: float
    dv01: tuple[float, ...]


def day_returns(today: TreasuryDay, tomorrow: TreasuryDay) -> DayReturns:
    r"""Return the return of each universe tenor from the close of ``today`` to ``tomorrow``.

    For a tenor present on both days, with the bond issued at par on day :math:`t`, and
    :math:`P_0, P_1, P_{roll}` its dirty prices on day :math:`t`'s curve at :math:`t`, on
    day :math:`t+1`'s curve at :math:`t+1`, and on the *unchanged* day-:math:`t` yields
    re-dated to :math:`t+1`:

    .. math::
        R = \frac{P_1}{P_0} - 1,\quad
        R_{carry} = \frac{P_{roll}}{P_0} - 1,\quad
        R_{rates} = R - R_{carry},\quad
        \mathrm{DV01} = \frac{\mathrm{DV01}_{100}(P_0)}{P_0}

    and the cash leg is :math:`y_{3m,t}\,(t_{+1}-t)/365`, the 3-month yield read as a
    simple ACT/365 rate (as bondlab reads a bill). The roll is the unchanged curve one
    day older, so it includes accrual and roll-down.

    Raises
    ------
    ValueError
        If ``tomorrow`` is not after ``today``; the message names both dates.

    References
    ----------
    .. [1] Fabozzi, F. J. (ed.), *Handbook of Fixed Income Securities*, 8th ed., chapter
       on return analysis (carry and roll-down versus yield-change return).
    .. [2] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*: bills of
       six months or less as simple ACT/365 rates.
    """
    if tomorrow.day <= today.day:
        msg = f"tomorrow ({tomorrow.day}) must be after today ({today.day})"
        raise ValueError(msg)
    curve_0 = treasury_curve(today, _SCHEME).curve
    curve_1 = treasury_curve(tomorrow, _SCHEME).curve
    same = TreasuryDay(day=tomorrow.day, yields=today.yields)
    curve_same = treasury_curve(same, _SCHEME).curve

    total: list[float] = []
    carry: list[float] = []
    rates: list[float] = []
    dv01: list[float] = []
    for tenor in UNIVERSE:
        if tenor not in today.yields or tenor not in tomorrow.yields:
            for series in (total, carry, rates, dv01):
                series.append(math.nan)
            continue
        issue = today.day
        maturity = tenor.maturity_from(issue)
        bond: Bond = (
            treasury_bill(issue_date=issue, maturity_date=maturity)
            if tenor.is_bill
            else FixedRateBond.us_treasury(
                issue_date=issue, maturity_date=maturity, coupon_rate=today.yields[tenor]
            )
        )
        p0 = dirty_price_from_curve(bond, curve_0, issue)
        p1 = dirty_price_from_curve(bond, curve_1, tomorrow.day)
        p_roll = dirty_price_from_curve(bond, curve_same, tomorrow.day)
        total.append(p1 / p0 - 1.0)
        carry.append(p_roll / p0 - 1.0)
        rates.append((p1 / p0 - 1.0) - (p_roll / p0 - 1.0))
        dv01.append(curve_dv01(bond_curve_pricer(bond, issue), curve_0) / p0)

    short = today.yields.get(_FUNDING_TENOR)
    funding = math.nan if short is None else short * (tomorrow.day - today.day).days / _DAYS_IN_YEAR
    return DayReturns(
        total=tuple(total),
        carry_roll=tuple(carry),
        rates=tuple(rates),
        funding=funding,
        dv01=tuple(dv01),
    )
