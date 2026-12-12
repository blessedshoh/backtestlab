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

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import TreasuryDay, treasury_curve
from bondlab.instruments.base import Bond
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.instruments.zero_coupon import treasury_bill
from bondlab.pricing.curve_pricing import dirty_price_from_curve, remaining_leg
from bondlab.risk.bump import bond_curve_pricer, curve_dv01
from numpy.typing import NDArray

from backtestlab.universe import UNIVERSE

_SCHEME = MonotoneConvex()
_FUNDING_TENOR = next(t for t in UNIVERSE if t.label == "3 Mo")
_DAYS_IN_YEAR = 365


@dataclass(frozen=True, slots=True)
class DayReturns:
    """One day's returns per universe column; a tenor missing on either day is ``nan``.

    ``total = carry_roll + rates``; ``funding`` is the cash return of the day (``nan`` if
    the 3-month yield is missing); ``dv01`` is the positive price change per 1 bp of the
    continuously compounded zero curve at the start of the day (bondlab's ``curve_dv01``,
    the bump of the zero curve, not of the par yields), as a fraction of the dirty price.
    """

    total: tuple[float, ...]
    carry_roll: tuple[float, ...]
    rates: tuple[float, ...]
    funding: float
    dv01: tuple[float, ...]


def _curve_is_sound(bond: Bond, curve: DiscountCurve, as_of: date) -> bool:
    """Say whether ``curve`` gives finite, positive, non-increasing factors at the bond's flows.

    bondlab's ``MonotoneConvex`` has a defect on an interval whose end forwards are
    equal up to rounding (two equal neighbouring par yields): a node-forward difference
    of about -1e-17 instead of 0 selects Hagan-West region 4, where
    ``eta = g1 / (g1 + g0)`` rounds to exactly 1 and ``(1 - eta)**2`` is 0, giving
    ``0 / 0`` at the end of the interval. The curve then returns discount factors above
    1 (or nan) there. With non-negative forwards the discount factors cannot increase,
    so a rise, a non-positive value or a non-finite one marks the curve as unusable.
    """
    dates = [flow.payment_date for flow in remaining_leg(bond, as_of).flows]
    factors = curve.discount_factors(dates)
    return bool(
        np.isfinite(factors).all() and (factors > 0.0).all() and (np.diff(factors) <= 0.0).all()
    )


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

    A curve whose discount factors at the bond's flows are not finite, positive and
    non-increasing is unusable (``_curve_is_sound``: a bondlab ``MonotoneConvex`` defect);
    the cells that need it are ``nan``: all of ``total`` and ``rates`` for the day's
    curve, ``carry_roll`` and ``rates`` for the re-dated one.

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
    same = TreasuryDay(day=tomorrow.day, yields=today.yields)
    # Scoped, not global: see ``_curve_is_sound`` for the bondlab 0/0 this guards against.
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        curve_0 = treasury_curve(today, _SCHEME).curve
        curve_1 = treasury_curve(tomorrow, _SCHEME).curve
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
        # The warning is silenced for these pricing calls only: the curves are checked
        # right after (``_curve_is_sound``) and the affected cells become nan.
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            p0 = dirty_price_from_curve(bond, curve_0, issue)
            p1 = dirty_price_from_curve(bond, curve_1, tomorrow.day)
            p_roll = dirty_price_from_curve(bond, curve_same, tomorrow.day)
            sound_0 = _curve_is_sound(bond, curve_0, issue)
            sound_1 = _curve_is_sound(bond, curve_1, tomorrow.day)
            sound_same = _curve_is_sound(bond, curve_same, tomorrow.day)
            bp = curve_dv01(bond_curve_pricer(bond, issue), curve_0) / p0 if sound_0 else math.nan
        has_total = sound_0 and sound_1
        has_carry = sound_0 and sound_same
        total.append(p1 / p0 - 1.0 if has_total else math.nan)
        carry.append(p_roll / p0 - 1.0 if has_carry else math.nan)
        rates.append((p1 / p0 - 1.0) - (p_roll / p0 - 1.0) if has_total and has_carry else math.nan)
        dv01.append(bp if math.isfinite(bp) and bp > 0.0 else math.nan)

    short = today.yields.get(_FUNDING_TENOR)
    funding = math.nan if short is None else short * (tomorrow.day - today.day).days / _DAYS_IN_YEAR
    return DayReturns(
        total=tuple(total),
        carry_roll=tuple(carry),
        rates=tuple(rates),
        funding=funding,
        dv01=tuple(dv01),
    )


SOURCE = "U.S. Department of the Treasury, Daily Treasury Par Yield Curve Rates"
METHOD = "MonotoneConvex"
_PERCENT = 100.0
_FIELDS = ("total", "carry_roll", "rates", "dv01")

Matrix = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class MarketHistory:
    """Daily constant-maturity returns of the universe, one row per stored day.

    Row *d* of ``total``, ``carry_roll``, ``rates`` and ``dv01`` (and entry *d* of
    ``funding``) is :math:`r(d)`, the return from the close of day *d* to the close of day
    *d+1*; the last row is ``nan`` because tomorrow is unknown. ``yields`` is the par yield
    of the day in percent (decimal times 100), ``nan`` where not published. All arrays are
    float64, ``D x 8`` in universe order, except ``funding`` which is ``(D,)``. Equality is
    identity: compare the arrays with ``numpy.testing.assert_array_equal``.
    """

    days: tuple[date, ...]
    yields: Matrix
    total: Matrix
    carry_roll: Matrix
    rates: Matrix
    dv01: Matrix
    funding: NDArray[np.float64]
    method: str = METHOD
    source: str = SOURCE

    def __post_init__(self) -> None:
        """Check that every array has the shape of ``days`` by the eight universe columns."""
        shape = (len(self.days), len(UNIVERSE))
        for name in ("yields", *_FIELDS):
            array: Matrix = getattr(self, name)
            if array.shape != shape:
                msg = f"{name} has shape {array.shape}, expected {shape}"
                raise ValueError(msg)
        if self.funding.shape != (len(self.days),):
            msg = f"funding has shape {self.funding.shape}, expected {(len(self.days),)}"
            raise ValueError(msg)


def _yield_row(day: TreasuryDay) -> Matrix:
    """Percent yields of the universe tenors only; the other tenors are ignored."""
    return np.array(
        [_PERCENT * day.yields[t] if t in day.yields else math.nan for t in UNIVERSE],
        dtype=np.float64,
    )


def _day_from_row(day: date, row: Matrix) -> TreasuryDay:
    """Restrict a day to the universe, with yields as ``percent / 100``.

    Going through the stored percent value makes ``build_history`` and ``extend_history``
    price the very same decimals, so an extended history equals a rebuilt one bit for bit.
    """
    return TreasuryDay(
        day=day,
        yields={
            t: float(p) / _PERCENT for t, p in zip(UNIVERSE, row, strict=True) if not np.isnan(p)
        },
    )


def _returns(days: Sequence[TreasuryDay]) -> tuple[Matrix, Matrix, Matrix, Matrix, Matrix]:
    """Compute the returns of each consecutive pair, plus a trailing ``nan`` row."""
    n = len(days)
    out = [np.full((n, len(UNIVERSE)), np.nan) for _ in _FIELDS]
    funding = np.full(n, np.nan)
    for d in range(n - 1):
        result = day_returns(days[d], days[d + 1])
        for matrix, values in zip(
            out, (result.total, result.carry_roll, result.rates, result.dv01), strict=True
        ):
            matrix[d] = values
        funding[d] = result.funding
    return out[0], out[1], out[2], out[3], funding


def _trading_days(days: Sequence[TreasuryDay]) -> list[TreasuryDay]:
    """Keep the days with at least one universe yield.

    The Treasury's files list some holidays (for example Columbus Day) with no yields at
    all; those are not trading days and have no curve.
    """
    return [d for d in days if any(t in d.yields for t in UNIVERSE)]


def _require_increasing(days: Sequence[TreasuryDay]) -> None:
    for before, after in itertools.pairwise(days):
        if after.day <= before.day:
            msg = f"days must be strictly increasing; {after.day} follows {before.day}"
            raise ValueError(msg)


def build_history(days: Sequence[TreasuryDay]) -> MarketHistory:
    r"""Build the returns matrix of a run of Treasury days, oldest first.

    Days with none of the eight universe yields (holidays the Treasury lists with blank
    rows) are dropped first. Every other day is restricted to the universe's eight
    tenors, so the pillar set of the curve never changes between days. Then, with
    :math:`r(d)` = ``day_returns(days[d], days[d+1])``, row *d* of each matrix is
    :math:`r(d)` and the last row is ``nan``.

    Raises
    ------
    ValueError
        If no day has a universe yield, or the days are not strictly increasing; the
        message names the dates.

    References
    ----------
    .. [1] Fabozzi, F. J. (ed.), *Handbook of Fixed Income Securities*, 8th ed., chapter
       on return analysis (holding-period return from consecutive curves).
    .. [2] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*.
    """
    days = _trading_days(days)
    if not days:
        msg = "build_history needs at least one day with a universe yield; got no days"
        raise ValueError(msg)
    _require_increasing(days)
    yields = np.vstack([_yield_row(d) for d in days])
    canonical = [_day_from_row(d.day, row) for d, row in zip(days, yields, strict=True)]
    total, carry_roll, rates, dv01, funding = _returns(canonical)
    return MarketHistory(
        days=tuple(d.day for d in days),
        yields=yields,
        total=total,
        carry_roll=carry_roll,
        rates=rates,
        dv01=dv01,
        funding=funding,
    )


def extend_history(history: MarketHistory, newer: Sequence[TreasuryDay]) -> MarketHistory:
    """Append newer days to a history; the result equals ``build_history`` of all the days.

    Days without a universe yield are dropped, as in ``build_history``. The old last row
    was ``nan`` (tomorrow was unknown); it is recomputed from the stored last-day yields
    and the first newer day, and the new rows follow. The stored yields are the percent
    values ``build_history`` priced from, so nothing drifts.

    Raises
    ------
    ValueError
        If ``newer`` is not strictly increasing, or starts on or before the history's
        last day (overlap, or going back in time); the message names the dates.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*.
    """
    newer = _trading_days(newer)
    if not newer:
        return history
    last = history.days[-1]
    if newer[0].day <= last:
        kind = "go back in time" if newer[-1].day < last else "overlap the history"
        msg = f"newer days {newer[0].day}..{newer[-1].day} {kind}, which already ends on {last}"
        raise ValueError(msg)
    _require_increasing(newer)
    new_yields = np.vstack([_yield_row(d) for d in newer])
    tail = [
        _day_from_row(history.days[-1], history.yields[-1]),
        *(_day_from_row(d.day, row) for d, row in zip(newer, new_yields, strict=True)),
    ]
    total, carry_roll, rates, dv01, funding = _returns(tail)
    return MarketHistory(
        days=(*history.days, *(d.day for d in newer)),
        yields=np.vstack([history.yields, new_yields]),
        total=np.vstack([history.total[:-1], total]),
        carry_roll=np.vstack([history.carry_roll[:-1], carry_roll]),
        rates=np.vstack([history.rates[:-1], rates]),
        dv01=np.vstack([history.dv01[:-1], dv01]),
        funding=np.concatenate([history.funding[:-1], funding]),
        method=history.method,
        source=history.source,
    )
