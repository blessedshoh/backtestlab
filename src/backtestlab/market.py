"""Constant-maturity Treasury returns: one day split into carry-and-roll and rates.

Each universe tenor is a par instrument issued on the day: a bill for six months or
less, a par note otherwise (bondlab's reading of the Treasury's curve; notes issued from
the 28th on pay on the end-of-month cycle, see ``par_instrument``). Holding it from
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

import calendar
import itertools
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
from bondlab.curves.bootstrap import BondQuote, BootstrapInstrument, DepositQuote, bootstrap
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.curves.interpolation import MonotoneConvex
from bondlab.data.treasury import Tenor, TreasuryDay
from bondlab.instruments.base import Bond
from bondlab.instruments.fixed_rate_bond import FixedRateBond
from bondlab.instruments.zero_coupon import treasury_bill
from bondlab.pricing.curve_pricing import dirty_price_from_curve, remaining_leg
from bondlab.risk.bump import bond_curve_pricer, curve_dv01
from bondlab.time.calendars import UnitedStates
from bondlab.time.conventions import BusinessDayConvention
from bondlab.time.daycount import Act365Fixed, ActActICMA
from bondlab.time.frequency import Frequency
from bondlab.time.schedule import DateGeneration
from numpy.typing import NDArray

from backtestlab.universe import UNIVERSE

_SCHEME = MonotoneConvex()
_FUNDING_TENOR = next(t for t in UNIVERSE if t.label == "3 Mo")
_DAYS_IN_YEAR = 365
# From this day of the month on, a note follows the end-of-month cycle (``par_instrument``).
_EOM_CYCLE_FROM_DAY = 28
_COUPON_MONTHS = 6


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
    """Say whether ``curve`` gives finite, positive factors at the bond's flows, falling from 1.

    bondlab's ``MonotoneConvex`` has a defect on an interval whose end forwards are
    equal up to rounding (two equal neighbouring par yields): a node-forward difference
    of about -1e-17 instead of 0 selects Hagan-West region 4, where
    ``eta = g1 / (g1 + g0)`` rounds to exactly 1 and ``(1 - eta)**2`` is 0, giving
    ``0 / 0`` at the end of the interval. The curve then returns discount factors above
    1 (or nan) there. With non-negative forwards the discount factors cannot increase
    from 1, their value on the curve's date, so the factors are checked from a leading
    1: a rise (including a first factor above 1, which a bill's single flow would
    otherwise hide), a non-positive value or a non-finite one marks the curve as unusable.
    ``day_returns`` also treats any floating-point error raised while building or pricing
    a curve as unsound (``_floating_point_errors``).
    """
    dates = [flow.payment_date for flow in remaining_leg(bond, as_of).flows]
    factors = np.concatenate(([1.0], curve.discount_factors(dates)))
    return bool(
        np.isfinite(factors).all() and (factors > 0.0).all() and (np.diff(factors) <= 0.0).all()
    )


@contextmanager
def _floating_point_errors(seen: list[str]) -> Iterator[None]:
    """Record numpy floating-point errors raised inside the block in ``seen``, not warn.

    Every kind (divide by zero, overflow, underflow, invalid) is passed to a local
    handler that appends its name; ``np.errstate`` restores the caller's settings and
    handler on exit, so nothing is silenced outside the block.
    """

    def record(kind: str, _flag: int) -> None:
        seen.append(kind)

    with np.errstate(all="call", call=record):
        yield


def _month_end_after(day: date, months: int) -> date:
    """Return the last day of the month ``months`` calendar months after ``day``'s month."""
    total = day.month - 1 + months
    year, month = day.year + total // 12, total % 12 + 1
    return date(year, month, calendar.monthrange(year, month)[1])


def par_instrument(tenor: Tenor, issue: date, rate: float) -> Bond:
    r"""Return the constant-maturity instrument of ``tenor`` issued at par on ``issue``.

    A tenor of six months or less is a bill, ``treasury_bill`` maturing on
    ``tenor.maturity_from(issue)`` (bondlab's reading of the Treasury curve). A longer one
    is a semiannual note with coupon ``rate`` on bondlab's US Treasury conventions
    (``FixedRateBond.us_treasury``: ACT/ACT ICMA, SIFMA calendar, Following, T+1), always
    maturing on the exact tenor :math:`M` = ``tenor.maturity_from(issue)``. Its coupon
    dates depend on the issue day of the month :math:`d`:

    * :math:`d \le 27`: it pays on day :math:`d` every six months; every period is regular
      and no coupon date is a month end.
    * :math:`d \ge 28`: it pays on the **month-end cycle**, the last day of every sixth
      month from issue. The first coupon, on the last day of the sixth month after issue,
      is long by the :math:`k` days from ``issue`` to its month end (none if ``issue`` is a
      month end); the last period runs from the last cycle date before :math:`M` to
      :math:`M` and is short by the days from :math:`M` to its month end (none if
      :math:`M` is a month end). Both stubs accrue pro rata over their notional
      month-end-to-month-end half-year :math:`N` (ICMA Rule 251): first coupon
      :math:`\tfrac{c}{2}(1 + k/N)`, last :math:`\tfrac{c}{2}\,(M - s)/N` from its start
      :math:`s`. Every other coupon is exactly :math:`c/2`.

    Why. bondlab 0.3.1's ``us_treasury`` with ``maturity_from`` dates a note issued on
    the 28th or later on the same day of the month, so some coupon dates are clamped to,
    or fall on, a month end (Feb 28/29, or the 30th of a 30-day month). bondlab then
    takes the end-of-month rule from the *period end*: it treats each period ending on
    such a date as a long stub against the end-of-month quasi-period and pays
    :math:`c/2` plus the extra days pro rata over that quasi-period, on every such date.
    The par note overpays, the curve that prices it at par is distorted with it, and the
    constant-maturity return jumps at month ends (defect D1: +0.18 % from 1990-08-30 to
    08-31 for the 10 Yr with its yield unchanged, against 0.024 % of accrual).

    The short last period is built here, not left to bondlab: given a maturity off the
    month-end cycle bondlab's regularity test (six months back from :math:`M`, the
    end-of-month rule taken from :math:`M`) calls e.g. 2024-02-29 to 2024-08-30 a
    regular period and would pay a full :math:`c/2`; its notional period is set to the
    month-end half-year around it instead. The maturity stays exact so the curve's
    pillars, one per tenor, move one calendar day a day, except where ``maturity_from``
    clamps to the end of a shorter month. For a note (whole years) that is only February:
    from Feb 28 to Feb 29 of a leap year a pillar maturing in a common year does not move
    (both days mature on Feb 28), and from Feb 28 to Mar 1 of a common year one maturing
    in a leap year moves two days (over Feb 29). A bill (3 or 6 months) meets the same
    clamping whenever its issue month and maturity month differ in length: its pillar
    stands still at the end of a month longer than the maturity's (3 Mo, 2025-11-29 ->
    11-30: both mature on 2026-02-28) and steps several days at the end of a shorter one
    (3 Mo, 2025-02-28 -> 03-01: 05-28 -> 06-01).

    Leap years in the carry (accepted, R25). Each half-year pays :math:`c/2` however
    many days it has, so two notes with the same number of coupons whose lives hold a
    different number of Feb 29s pay a different coupon per day. On Feb 27 -> 28 the note
    held (issued on the 27th) and tomorrow's pillar note (issued on the 28th, on the
    month-end cycle) differ so: the row's carry is about one day of accrual low when
    the 27th is in a leap year, and about one day high in a common year for notes
    maturing in a leap year (2025-02-27 -> 28: 2.1 and 2.3 days of accrual for the 3 Yr
    and 7 Yr, against about 1). One row a year, for some tenors.
    The same cycle switch happens on every 27 -> 28 row, not only in February. The note
    held from day t is issued on t; the pillar notes that define the next curve are issued
    on t + 1. A note issued on the 28th or later pays on the month-end cycle with a long
    first coupon, so on a 27 -> 28 row the held note's cash-flow timing differs from
    that of the notes defining the next curve, and ``carry_roll`` (so ``total``) picks up
    a small convention effect: in some months it is visibly low, for example in some
    Augusts. It is under one day of accrual, on at most one row a year. This is a
    documented convention, not a fix: par yields do not say which coupon cycle they
    assume, and the cycle changes between consecutive issue days, so removing the
    effect would need a different curve model.

    Raises
    ------
    ValueError
        If ``tenor`` is a note whose length is not a whole number of half-years (every
        Treasury note and bond tenor is a whole number of years).

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Uniform Offering Circular*, 31 CFR Part 356,
       Appendix B (price and accrued-interest formulas for notes and bonds): a regular
       half-year pays :math:`c/2` whatever its number of days; irregular first periods
       are paid pro rata. Notes dated at a month end (the 2-, 5- and 7-year) pay on
       month ends: the month-end coupon cycle used here from the 28th on.
    .. [2] ICMA, *Rule 251*: actual/actual accrual over notional (quasi-coupon) periods,
       for the long first and the short last coupon.
    .. [3] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*: bills of
       six months or less, par notes beyond.
    """
    if tenor.is_bill:
        return treasury_bill(issue_date=issue, maturity_date=tenor.maturity_from(issue))
    return _par_note(tenor, issue, rate)


def _par_note(tenor: Tenor, issue: date, rate: float) -> FixedRateBond:
    """Return ``par_instrument`` of a note tenor, typed as the note it is."""
    if tenor.months % _COUPON_MONTHS:
        msg = (
            f"tenor {tenor.label!r} of {tenor.months} months is not a whole number of "
            f"{_COUPON_MONTHS}-month coupon periods, so its note would start with a stub"
        )
        raise ValueError(msg)
    maturity = tenor.maturity_from(issue)
    if issue.day < _EOM_CYCLE_FROM_DAY:
        return FixedRateBond.us_treasury(issue_date=issue, maturity_date=maturity, coupon_rate=rate)
    last_cycle = _month_end_after(maturity, -_COUPON_MONTHS)
    cycle_end = _month_end_after(maturity, 0)
    # ``us_treasury``'s conventions, spelled out because it has no penultimate date.
    note = FixedRateBond.create(
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=rate,
        frequency=Frequency.SEMIANNUAL,
        day_count=ActActICMA(),
        calendar=UnitedStates(),
        business_day_convention=BusinessDayConvention.FOLLOWING,
        termination_business_day_convention=BusinessDayConvention.UNADJUSTED,
        date_generation=DateGeneration.BACKWARD,
        end_of_month=True,
        settlement_days=1,
        ex_dividend_days=0,
        face=100.0,
        redemption=100.0,
        first_coupon_date=_month_end_after(issue, _COUPON_MONTHS),
        penultimate_coupon_date=last_cycle,
    )
    if maturity == cycle_end:
        return note
    *body, last = note.schedule.periods
    short = replace(last, is_stub=True, reference_start=last_cycle, reference_end=cycle_end)
    return replace(note, schedule=replace(note.schedule, periods=(*body, short)))


def par_curve(day: TreasuryDay) -> DiscountCurve:
    r"""Bootstrap the day's discount curve from its ``par_instrument``\s, under monotone convex.

    Each published tenor is a pillar: a bill as a simple ACT/365 deposit at its yield, a
    note as ``par_instrument`` at a clean price of 100 settling on the day. This is
    bondlab's ``treasury_curve`` with the notes of ``par_instrument`` in place of
    ``us_treasury(issue_date=day, maturity_date=tenor.maturity_from(day))``, so that the
    curve and the bond held on it are the same instrument and no pillar carries bondlab's
    false month-end stubs (see ``par_instrument``).

    Raises
    ------
    ValueError
        If the day has no yields; the message names the day.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*: par
       yields read from a monotone convex fit.
    .. [2] Hagan, P. S. and West, G., "Interpolation Methods for Curve Construction",
       *Applied Mathematical Finance* 13(2), 2006.
    .. [3] U.S. Department of the Treasury, *Uniform Offering Circular*, 31 CFR Part 356,
       Appendix B, Section I.B (bills of a half-year or less: simple ACT/365).
    """
    if not day.yields:
        msg = f"{day.day} has no yields to build a curve from"
        raise ValueError(msg)
    instruments: list[BootstrapInstrument] = []
    for tenor in sorted(day.yields, key=lambda t: t.sort_key):
        rate = day.yields[tenor]
        if tenor.is_bill:
            maturity = tenor.maturity_from(day.day)
            instruments.append(
                DepositQuote(maturity_date=maturity, rate=rate, day_count=Act365Fixed())
            )
        else:
            bond = _par_note(tenor, day.day, rate)
            instruments.append(BondQuote(bond=bond, clean_price=100.0, settlement_date=day.day))
    return bootstrap(
        reference_date=day.day, day_count=Act365Fixed(), scheme=_SCHEME, instruments=instruments
    )


@dataclass(frozen=True, slots=True)
class _Priced:
    """One tenor's prices on today's, tomorrow's and the re-dated curve, and its DV01.

    ``sound`` says whether each of the three curves passed ``_curve_is_sound`` for the
    bond; ``dv01`` is the fraction of the price per bp, ``nan`` if not known.
    """

    p0: float
    p1: float
    p_roll: float
    sound: tuple[bool, bool, bool]
    dv01: float


def _price(
    bond: Bond,
    issue: date,
    tomorrow: date,
    curves: tuple[DiscountCurve, DiscountCurve, DiscountCurve],
    errors: tuple[list[str], list[str], list[str]],
) -> _Priced:
    """Price ``bond`` on today's, tomorrow's and the re-dated curve, recording errors."""
    curve_0, curve_1, curve_same = curves
    with _floating_point_errors(errors[0]):
        p0 = dirty_price_from_curve(bond, curve_0, issue)
        sound_0 = _curve_is_sound(bond, curve_0, issue)
    with _floating_point_errors(errors[1]):
        p1 = dirty_price_from_curve(bond, curve_1, tomorrow)
        sound_1 = _curve_is_sound(bond, curve_1, tomorrow)
    with _floating_point_errors(errors[2]):
        p_roll = dirty_price_from_curve(bond, curve_same, tomorrow)
        sound_same = _curve_is_sound(bond, curve_same, tomorrow)
    # The bumped curves are curves of their own: an error there loses the DV01 only.
    errors_bump: list[str] = []
    with _floating_point_errors(errors_bump):
        bp = curve_dv01(bond_curve_pricer(bond, issue), curve_0) / p0 if sound_0 else math.nan
    return _Priced(
        p0=p0,
        p1=p1,
        p_roll=p_roll,
        sound=(sound_0, sound_1, sound_same),
        dv01=math.nan if errors_bump else bp,
    )


def _cells(cell: _Priced | None, clean: tuple[bool, bool, bool]) -> tuple[float, ...]:
    """Return ``(total, carry_roll, rates, dv01)`` of one tenor; ``nan`` where unusable.

    A curve is usable for the bond when it passed ``_curve_is_sound`` for it and raised no
    floating-point error (``clean``); ``None`` is a tenor missing on either day.
    """
    if cell is None:
        return (math.nan,) * 4
    sound_0, sound_1, sound_same = (a and b for a, b in zip(cell.sound, clean, strict=True))
    has_total = sound_0 and sound_1
    has_carry = sound_0 and sound_same
    whole = cell.p1 / cell.p0 - 1.0 if has_total else math.nan
    roll = cell.p_roll / cell.p0 - 1.0 if has_carry else math.nan
    rates = whole - roll if has_total and has_carry else math.nan
    bp = cell.dv01 if sound_0 else math.nan
    return whole, roll, rates, bp if math.isfinite(bp) and bp > 0.0 else math.nan


def day_returns(today: TreasuryDay, tomorrow: TreasuryDay) -> DayReturns:
    r"""Return the return of each universe tenor from the close of ``today`` to ``tomorrow``.

    For a tenor present on both days, with the bond ``par_instrument(tenor, t, y_t)``
    issued at par on day :math:`t`, and :math:`P_0, P_1, P_{roll}` its dirty prices on
    day :math:`t`'s ``par_curve`` at :math:`t`, on day :math:`t+1`'s at :math:`t+1`, and
    on the *unchanged* day-:math:`t` yields re-dated to :math:`t+1`:

    .. math::
        R = \frac{P_1}{P_0} - 1,\quad
        R_{carry} = \frac{P_{roll}}{P_0} - 1,\quad
        R_{rates} = R - R_{carry},\quad
        \mathrm{DV01} = \frac{\mathrm{DV01}_{100}(P_0)}{P_0}

    and the cash leg is :math:`y_{3m,t}\,(t_{+1}-t)/365`, the 3-month yield read as a
    simple ACT/365 rate (as bondlab reads a bill). The roll is the unchanged curve one
    day older, so it includes accrual and roll-down.

    A curve is unusable for a bond when its discount factors at the bond's flows are not
    finite, positive and non-increasing from 1 (``_curve_is_sound``: a bondlab
    ``MonotoneConvex`` defect), and for every bond when numpy raised any floating-point
    error while it was built or priced (the errors are recorded per curve inside this
    function, not silenced). The cells that need an unusable curve are ``nan``: ``total``
    and ``rates`` for today's or tomorrow's, ``carry_roll`` and ``rates`` for today's or
    the re-dated one, ``dv01`` for today's (or when its bumped curves raise).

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
    # One error list per curve: any floating-point error while building or pricing on a
    # curve makes it unsound for every bond (see ``_curve_is_sound``).
    errors_0: list[str] = []
    errors_1: list[str] = []
    with _floating_point_errors(errors_0):
        curve_0 = par_curve(today)
    with _floating_point_errors(errors_1):
        curve_1 = par_curve(tomorrow)
    # Unchanged yields: the re-dated curve has the very inputs of tomorrow's, so the
    # bootstrap would return the same curve; reuse it (a third of the cost of a day).
    if tomorrow.yields == today.yields:
        curve_same, errors_same = curve_1, errors_1
    else:
        errors_same = []
        with _floating_point_errors(errors_same):
            curve_same = par_curve(same)

    curves = (curve_0, curve_1, curve_same)
    errors = (errors_0, errors_1, errors_same)
    priced = [
        _price(
            par_instrument(t, today.day, today.yields[t]), today.day, tomorrow.day, curves, errors
        )
        if t in today.yields and t in tomorrow.yields
        else None
        for t in UNIVERSE
    ]
    clean = (not errors_0, not errors_1, not errors_same)
    cells = [_cells(cell, clean) for cell in priced]
    total, carry, rates, dv01 = (tuple(c[k] for c in cells) for k in range(4))

    short = today.yields.get(_FUNDING_TENOR)
    funding = math.nan if short is None else short * (tomorrow.day - today.day).days / _DAYS_IN_YEAR
    return DayReturns(total=total, carry_roll=carry, rates=rates, funding=funding, dv01=dv01)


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
    *d+1*; the last row is ``nan`` because tomorrow is unknown. ``funding`` on a day
    without a 3 Mo yield carries the last one forward (see ``build_history``). ``yields`` is
    the par yield of the day in percent (decimal times 100), ``nan`` where not published.
    All arrays are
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


def _returns(
    days: Sequence[TreasuryDay], carried: float = math.nan
) -> tuple[Matrix, Matrix, Matrix, Matrix, Matrix]:
    """Compute the returns of each consecutive pair, plus a trailing ``nan`` row.

    ``funding`` follows the carry-forward convention of ``build_history``; ``carried`` is
    the 3 Mo yield (decimal) of the latest day before ``days[0]`` that has one (``nan``:
    none).
    """
    n = len(days)
    out = [np.full((n, len(UNIVERSE)), np.nan) for _ in _FIELDS]
    funding = np.full(n, np.nan)
    rate = carried
    for d in range(n - 1):
        result = day_returns(days[d], days[d + 1])
        for matrix, values in zip(
            out, (result.total, result.carry_roll, result.rates, result.dv01), strict=True
        ):
            matrix[d] = values
        short = days[d].yields.get(_FUNDING_TENOR)
        if short is not None:
            rate = short
            funding[d] = result.funding
        else:
            funding[d] = rate * (days[d + 1].day - days[d].day).days / _DAYS_IN_YEAR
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

    Funding on a day with no 3 Mo yield (a modelling convention, last observation carried
    forward): the most recent earlier day's 3 Mo yield :math:`y_{3m,e}`, known at the close
    of day *d*, over day *d*'s own calendar gap,
    :math:`f_d = y_{3m,e}\,(t_{d+1} - t_d)/365`; ``nan`` only when no earlier day has one
    (the start of the history). A day without a 3 Mo yield so keeps its P/L, with the cash
    leg at the last known rate (the backtest drops a day whose funding is ``nan``).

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
    values ``build_history`` priced from, so nothing drifts; the 3 Mo yield carried into
    the new rows (``build_history``'s funding convention) is read from them too.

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
    earlier = history.yields[:-1, UNIVERSE.index(_FUNDING_TENOR)]
    known = np.flatnonzero(~np.isnan(earlier))
    carried = float(earlier[known[-1]]) / _PERCENT if known.size else math.nan
    total, carry_roll, rates, dv01, funding = _returns(tail, carried)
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
