"""Exercise 1: one day's constant-maturity returns.

Fill in ``day_returns`` below, then check your work against the engine's own tests:

    pytest exercises/test_returns.py -m "not edge"     the core maths
    pytest exercises/test_returns.py                   everything, including the edge cases

Rules of the game
-----------------
- Work from walkthroughs/01_data_and_returns.ipynb, not from the engine's source. Look at
  src/backtestlab/market.py only after your version passes.
- bondlab does the bond maths (prices, DV01), and two done-for-you helpers below give you
  the bond and the curves: ``par_instrument`` and ``par_curve``. Your job is to choose
  which bond to price, on which curve, at which date, and to put each answer in the right
  place.
- Yields in a ``TreasuryDay`` are decimals: 0.045 is 4.5%.

Symbols
-------
t       today; t+1 is ``tomorrow``, the next stored day (a weekend in between is fine)
P0      today's par bond, priced on today's curve, today
P1      the same bond, priced on tomorrow's curve, tomorrow
Proll   the same bond, priced tomorrow on today's yields ("a day passed, nothing moved")
"""

import math  # noqa: F401
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date

import numpy as np
from bondlab.curves.discount_curve import DiscountCurve
from bondlab.data.treasury import Tenor, TreasuryDay
from bondlab.instruments.base import Bond
from bondlab.pricing.curve_pricing import (
    dirty_price_from_curve,  # noqa: F401
    remaining_leg,
)
from bondlab.risk.bump import bond_curve_pricer, curve_dv01  # noqa: F401

from backtestlab import market
from backtestlab.market import DayReturns
from backtestlab.universe import UNIVERSE  # noqa: F401

DAYS_IN_YEAR = 365
FUNDING_LABEL = "3 Mo"  # the cash leg earns the 3-month yield


def par_instrument(tenor: Tenor, issue: date, rate: float) -> Bond:
    """Done for you. The par bond of ``tenor`` issued on ``issue`` with coupon ``rate``.

    Six months or less is a bill: no coupon, it pays 100 at maturity, a tenor after
    ``issue``. Longer maturities are notes paying half the coupon every six months and
    100 at maturity, exactly a tenor after ``issue`` (``tenor.maturity_from(issue)``).

    The month-end trap. The obvious note, "pay on the same day of the month as the issue",
    is wrong from the 28th on. Take a 10-year note issued on 30 August: it would pay on
    30 August and on "30 February", which does not exist, so on the last day of February.
    bondlab sees a coupon date on a month end and treats that half-year as an odd, longer
    period (a "stub"), so it pays half the coupon plus a day or so extra, every February,
    ten times. The note then pays more than a correct par note at that yield, the curve
    built from such notes is bent to match, and the daily return jumps at month ends.

    The fix follows the Treasury's own rule for notes dated at a month end: pay on month
    ends. A note issued on the 28th or later here pays on the last day of every sixth
    month. Its first coupon is a little long (it also covers the one to three days from
    the issue day to the month end) and its last coupon a little short (from the last
    month end to the exact maturity); each is paid for its actual days. Every coupon in
    between is exactly half the coupon rate. The maturity stays exact, so the curve's
    points move one day a day and nothing jumps at the month end. (February is the
    calendar's own exception: from 28 to 29 February of a leap year a point maturing in
    a common year stays on 28 February, and from 28 February to 1 March of a common year
    one maturing in a leap year moves two days, over 29 February.)

    It is the engine's ``backtestlab.market.par_instrument``: use it, don't rebuild it.
    """
    return market.par_instrument(tenor, issue, rate)


def par_curve(day: TreasuryDay) -> DiscountCurve:
    """Done for you. The discount curve of ``day``, built from its par bonds.

    Each published maturity of the day is one ``par_instrument``: a note at a clean price
    of 100, a bill at its yield read as a simple rate (so a bill is worth a little under
    100: it pays 100 at maturity). The curve (monotone convex, the Treasury's own method)
    is the one that prices every one of them exactly so. Today's note is therefore worth
    100 on today's curve, and today's bill 100 discounted at its yield.

    It is the engine's ``backtestlab.market.par_curve``: use it, don't rebuild it.
    """
    return market.par_curve(day)


def curve_is_sound(bond: Bond, curve: DiscountCurve, as_of: date) -> bool:
    """Done for you. Say whether ``curve`` gives usable discount factors for ``bond``.

    Only the edge-case tests need it. On rare days two neighbouring par yields are equal,
    and bondlab's MonotoneConvex then divides 0 by 0 at the end of that interval. The
    curve gives discount factors above 1 or ``nan`` there. With non-negative forward rates
    discount factors can only fall from 1 (their value today), so the factors are checked
    starting from a 1: a rise (a bill's one and only flow above 1 counts), a value of 0
    or less, or a non-finite value means the curve can't be used for this bond: every
    cell priced on it should be ``nan``.
    """
    dates = [flow.payment_date for flow in remaining_leg(bond, as_of).flows]
    factors = np.concatenate(([1.0], curve.discount_factors(dates)))
    return bool(
        np.isfinite(factors).all() and (factors > 0.0).all() and (np.diff(factors) <= 0.0).all()
    )


@contextmanager
def floating_point_errors(seen: list[str]) -> Iterator[None]:
    """Done for you. Inside the block, numpy's floating-point errors go into ``seen``.

    Instead of a warning (which fails the tests), each division by zero, overflow,
    underflow or invalid operation appends its name to ``seen``. Use one list per curve:

        errors_today: list[str] = []
        with floating_point_errors(errors_today):
            today_curve = par_curve(today)

    and price on that curve inside ``with floating_point_errors(errors_today):`` too. A
    curve whose list is not empty at the end is broken for every tenor. numpy's own
    settings are back as they were when the block ends.
    """

    def record(kind: str, _flag: int) -> None:
        seen.append(kind)

    with np.errstate(all="call", call=record):
        yield


def day_returns(today: TreasuryDay, tomorrow: TreasuryDay) -> DayReturns:
    """Return each universe tenor's return from the close of ``today`` to ``tomorrow``.

    Steps:

    1. If ``tomorrow.day`` is not after ``today.day``, raise ``ValueError`` with a message
       that names both dates and says "must be after".
    2. Build three curves with ``par_curve(day)``: today's, tomorrow's, and "same", which
       is today's yields dated tomorrow: ``TreasuryDay(day=tomorrow.day,
       yields=today.yields)``.
    3. For each tenor in ``UNIVERSE`` (eight, 3 Mo to 10 Yr):

       - If it is missing from either day's ``yields``, every series gets ``math.nan``.
       - Otherwise issue its par bond today: ``par_instrument(tenor, today.day,
         today.yields[tenor])``. It is a bill or a note as the tenor requires, with the
         month-end rule already applied (see its docstring for why it matters).
       - Price it with ``dirty_price_from_curve(bond, curve, as_of)``:
         P0 on today's curve as of today, P1 on tomorrow's curve as of tomorrow, Proll on
         the "same" curve as of tomorrow.
       - total = P1 / P0 - 1, carry_roll = Proll / P0 - 1, rates = total - carry_roll.
       - dv01 = ``curve_dv01(bond_curve_pricer(bond, today.day), today_curve) / P0``: the
         price change for 1 bp, as a fraction of the price.

    4. funding = the 3 Mo yield today x (calendar days to tomorrow) / 365, or ``math.nan``
       when today has no 3 Mo yield.
    5. Return ``DayReturns(total=..., carry_roll=..., rates=..., funding=..., dv01=...)``,
       each series a tuple of eight floats in ``UNIVERSE`` order.

    Edge cases (the tests marked ``edge``): build each curve, and price on it, inside
    ``floating_point_errors`` with that curve's own list, and call ``curve_is_sound`` for
    each bond on each curve. A curve is unsound for a bond if ``curve_is_sound`` says so,
    and for every bond if its list of errors is not empty. If today's or tomorrow's curve
    is unsound for a bond, its total and rates are ``nan``; if today's or the "same" curve
    is, its carry_roll and rates are ``nan``; if today's is, its dv01 is ``nan`` too.
    """
    raise NotImplementedError("your turn: price today's par bonds on the three curves")
