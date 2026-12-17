r"""The backtest loop: formula text in, daily dollar P/L out.

Timing (r(d) is the return from the close of day d to the close of day d+1): the formula
read on day *t* gives a target position; with delay *k* it is held over r(t+k), so
``held[d] = target[d - delay]`` and is 0 before the first target.

References
----------
.. [1] Fabozzi, F. J., *Fixed Income Mathematics*, 4th ed., McGraw-Hill, 2006, ch. 4
   (dollar duration and DV01: a position of :math:`h` dollars per bp holds :math:`h / DV01`
   of price exposure).
.. [2] Grinold, R. C. and Kahn, R. N., *Active Portfolio Management*, 2nd ed., McGraw-Hill,
   1999, ch. 16 (implementation delay and transaction costs in a backtest).
"""

import math
from dataclasses import dataclass
from datetime import date
from itertools import pairwise
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from backtestlab.deadline import check_deadline
from backtestlab.factors import TrailingFactors, trailing_factors
from backtestlab.formula.evaluate import evaluate_with_factors, uses_factors
from backtestlab.formula.parser import parse
from backtestlab.formula.tree import Node
from backtestlab.hedge import HedgeMode, hedge
from backtestlab.market import MarketHistory
from backtestlab.sizing import size
from backtestlab.universe import UNIVERSE, select

Array = NDArray[np.float64]

BOOK_DV01 = 10_000.0
_DELAYS = (0, 1)


@dataclass(frozen=True, slots=True)
class BacktestSettings:
    """What to run: the formula, the maturities, the hedge, the costs, the split and the delay.

    ``cost_bp`` is a cost in basis points of yield: changing the DV01 held by ``h``
    dollars per bp costs ``cost_bp * h`` dollars. ``split`` is the first
    out-of-sample day for ``split_metrics``; ``delay`` is the days between reading the
    formula and holding the position, 1 by default (0 trades at the close the formula
    reads, which no one can).
    """

    formula: str
    tenors: tuple[str, ...]
    hedge: HedgeMode
    cost_bp: float
    split: date
    delay: Literal[0, 1] = 1

    def __post_init__(self) -> None:
        """Reject settings that cannot run, naming the value."""
        if not self.formula.strip():
            msg = "formula is empty; write one such as '-delta(yield, 20)'"
            raise ValueError(msg)
        if not math.isfinite(self.cost_bp) or self.cost_bp < 0.0:
            msg = f"cost_bp must be a finite number of at least 0; got {self.cost_bp}"
            raise ValueError(msg)
        delay: object = self.delay  # the annotation is not enforced at run time
        if type(delay) is not int or delay not in _DELAYS:
            msg = f"delay must be the integer 0 or 1; got {delay!r} ({type(delay).__name__})"
            raise ValueError(msg)
        if self.hedge not in get_args(HedgeMode):
            msg = f"hedge must be one of {get_args(HedgeMode)}; got {self.hedge!r}"
            raise ValueError(msg)
        try:
            select(self.tenors)
        except ValueError as error:
            msg = f"tenors {self.tenors!r} cannot be selected: {error}"
            raise ValueError(msg) from error


@dataclass(frozen=True, slots=True, eq=False)
class BacktestResult:
    """Positions and daily dollar P/L, one row per stored day.

    ``positions`` is ``D x M`` in $ per bp (columns in maturity order): the position held
    over r(d). ``pnl``, ``carry_roll``, ``rates``, ``funding`` and ``costs`` are ``(D,)``
    in $ with ``pnl = carry_roll + rates - funding - costs``; the last day is ``nan``
    (tomorrow is unknown). Equality is identity: compare the arrays with numpy.
    """

    days: tuple[date, ...]
    positions: Array
    pnl: Array
    carry_roll: Array
    rates: Array
    funding: Array
    costs: Array
    settings: BacktestSettings


def _shift(target: Array, delay: int) -> Array:
    held: Array = np.zeros_like(target)
    held[delay:] = target[: len(target) - delay]
    return held


def run(
    market: MarketHistory, settings: BacktestSettings, *, deadline: float | None = None
) -> BacktestResult:
    r"""Run the formula over the history and return positions and dollar P/L.

    With :math:`h_{d,i}` the held DV01 in $ per bp and :math:`n_{d,i} = h_{d,i} /
    \mathrm{dv01}_{d,i}` the notional it implies, over r(d):

    .. math::
        \mathrm{part}_d = \sum_i n_{d,i}\,\mathrm{part}_{d,i}, \quad
        \mathrm{funding}_d = f_d \sum_i n_{d,i}, \quad
        \mathrm{costs}_d = c \sum_i |h_{d,i} - h_{d-1,i}|

    for ``part`` in carry_roll and rates, with :math:`c` = ``cost_bp``, :math:`h_{-1} = 0`
    and ``pnl = carry_roll + rates - funding - costs``. A held cell counts only on a day
    when its ``total``, ``carry_roll``, ``rates`` and ``dv01`` are finite (and ``dv01`` is
    positive); otherwise it adds 0 to every part. A day with no ``funding`` adds 0 for
    every cell; the stored history carries the last 3 Mo yield forward
    (``build_history``), so that is only a day before its first 3 Mo yield. Costs depend
    on the held positions only. The roll is not charged.
    The target is the formula, evaluated on the selected maturities, hedged (``parallel_slope``
    on trailing 250-day factors), then sized to a $10,000 per bp book; the parts are
    ``pnl_parts`` of the held positions (Fabozzi [1]; delay and costs after Grinold and
    Kahn [2]).

    ``deadline`` is an optional ``time.monotonic()`` instant, checked before the work and
    before every formula node (:mod:`backtestlab.deadline`); ``None`` checks nothing and
    changes no number.

    Raises
    ------
    FormulaError
        If the formula text does not parse or does not evaluate.
    ValueError
        If the hedge needs more maturities than are selected (naming the mode and count).
    RunTimeout
        If ``deadline`` passes before the formula is evaluated.

    References
    ----------
    .. [1] Fabozzi, *Fixed Income Mathematics*, 4th ed., ch. 4.
    .. [2] Grinold and Kahn, *Active Portfolio Management*, 2nd ed., ch. 16.
    """
    return _run(market, settings, None, deadline)


@dataclass(frozen=True, slots=True, eq=False)
class SharedFactors:
    """Trailing factors fitted once for one market and one set of maturities.

    ``factors`` is ``trailing_factors(market, columns)`` (default 250-day window), or
    ``None`` when the settings it was made for need no factors. The fit does not depend on
    the formula's numbers, so the luck tests make one with :func:`shared_factors` and
    hand it to :func:`run_shared` for every re-run. Equality is identity.
    """

    market: MarketHistory
    columns: tuple[int, ...]
    factors: TrailingFactors | None


def _factor_needs(
    tree: Node, settings: BacktestSettings, columns: tuple[int, ...]
) -> tuple[bool, bool]:
    """Return whether the formula, and whether the hedge, needs the trailing factors."""
    in_hedge = settings.hedge == "parallel_slope" and len(columns) >= 3  # noqa: PLR2004
    return uses_factors(tree), in_hedge


def shared_factors(
    market: MarketHistory, settings: BacktestSettings, *, deadline: float | None = None
) -> SharedFactors:
    """Fit the trailing factors that ``run(market, settings)`` would fit, once.

    They are fitted when the formula names ``level``, ``slope`` or ``curvature``, or the
    hedge is ``parallel_slope`` on at least 3 maturities; otherwise ``factors`` is
    ``None``. See :func:`backtestlab.factors.trailing_factors` for the fit (Litterman and
    Scheinkman, 1991).

    Raises
    ------
    FormulaError
        If the formula text does not parse.
    RunTimeout
        If ``deadline`` (a ``time.monotonic()`` instant) passes during the fit.
    """
    columns = select(settings.tenors)
    in_formula, in_hedge = _factor_needs(parse(settings.formula), settings, columns)
    fit = in_formula or in_hedge
    factors = trailing_factors(market, columns, deadline=deadline) if fit else None
    return SharedFactors(market, columns, factors)


def run_shared(
    market: MarketHistory,
    settings: BacktestSettings,
    shared: SharedFactors,
    *,
    deadline: float | None = None,
) -> BacktestResult:
    """Return ``run(market, settings)``, reusing the factors fitted in ``shared``.

    The result is bit-identical to :func:`run`: the same deterministic fit, done once
    instead of on every call. If ``shared`` holds no factors and these settings need them,
    they are fitted here.

    Raises
    ------
    ValueError
        If ``shared`` was made for another market or other maturities (naming both).
    FormulaError
        As :func:`run`.
    RunTimeout
        As :func:`run`, for ``deadline``.
    """
    columns = select(settings.tenors)
    if shared.market is not market or shared.columns != columns:
        msg = (
            f"shared factors were fitted for columns {shared.columns} of another market "
            f"or other maturities; these settings select columns {columns}"
        )
        raise ValueError(msg)
    return _run(market, settings, shared.factors, deadline)


def _run(
    market: MarketHistory,
    settings: BacktestSettings,
    factors: TrailingFactors | None,
    deadline: float | None,
) -> BacktestResult:
    """Do :func:`run`, with the trailing factors given (or ``None``: fitted if needed)."""
    check_deadline(deadline)
    columns = select(settings.tenors)
    labels = tuple(UNIVERSE[i].label for i in columns)
    tree = parse(settings.formula)
    in_formula, in_hedge = _factor_needs(tree, settings, columns)
    if factors is None and (in_formula or in_hedge):
        factors = trailing_factors(market, columns, deadline=deadline)
    raw = evaluate_with_factors(
        tree, market, columns, factors if in_formula else None, deadline=deadline
    )
    target = size(hedge(raw, settings.hedge, factors if in_hedge else None, labels), BOOK_DV01)
    check_deadline(deadline)
    held = _shift(target, settings.delay)

    pnl, carry_part, rates_part, funding_part, cost_part = pnl_parts(
        held, market, columns, settings.cost_bp
    )
    return BacktestResult(
        days=market.days,
        positions=held,
        pnl=pnl,
        carry_roll=carry_part,
        rates=rates_part,
        funding=funding_part,
        costs=cost_part,
        settings=settings,
    )


def _check_columns(columns: tuple[int, ...]) -> None:
    """Raise unless ``columns`` are distinct universe column numbers in increasing order."""
    last = len(UNIVERSE) - 1
    if not columns:
        msg = f"columns must name at least one column (0 to {last}); got {columns!r}"
        raise ValueError(msg)
    for column in columns:
        number: object = column
        if type(number) is not int:
            msg = (
                f"columns must be integers (universe column numbers 0 to {last}); got "
                f"{number!r} ({type(number).__name__}) in {columns!r}"
            )
            raise ValueError(msg)
        if not 0 <= column <= last:
            msg = f"column {column} is outside the universe's columns 0 to {last} in {columns!r}"
            raise ValueError(msg)
    if any(a >= b for a, b in pairwise(columns)):
        msg = f"columns must be strictly increasing, as select returns them; got {columns!r}"
        raise ValueError(msg)


def pnl_parts(
    held: Array, market: MarketHistory, columns: tuple[int, ...], cost_bp: float
) -> tuple[Array, Array, Array, Array, Array]:
    r"""Return the daily dollar ``(pnl, carry_roll, rates, funding, costs)`` of held DV01s.

    ``held`` is ``D x len(columns)``: :math:`h_{d,i}`, the DV01 in $ per bp held over r(d)
    in universe column ``columns[i]``. With :math:`n_{d,i} = h_{d,i} / \mathrm{dv01}_{d,i}`
    the notional it implies:

    .. math::
        \mathrm{part}_d = \sum_i n_{d,i}\,\mathrm{part}_{d,i}, \quad
        \mathrm{funding}_d = f_d \sum_i n_{d,i}, \quad
        \mathrm{costs}_d = c \sum_i |h_{d,i} - h_{d-1,i}|

    for ``part`` in carry_roll and rates, with :math:`c` = ``cost_bp`` (bp of yield, so $
    per $-per-bp traded), :math:`h_{-1} = 0` and ``pnl = carry_roll + rates - funding -
    costs``. A held cell counts only on a day when its ``total``, ``carry_roll``,
    ``rates`` and ``dv01`` are finite (and ``dv01`` is positive) and the day's funding is
    finite; otherwise it adds 0 to every part. Costs depend on the held positions only.
    The last day of every part is ``nan`` (tomorrow is unknown). This is ``run`` without
    the formula: a new path of positions is priced without evaluating anything (Fabozzi
    [1]; costs after Grinold and Kahn [2]).

    Raises
    ------
    ValueError
        If ``columns`` is empty, holds anything but integers from 0 to 7, or is not
        strictly increasing (as ``select`` returns it); or if ``held`` is not
        ``D x len(columns)``. The message names the offending values or both shapes.

    References
    ----------
    .. [1] Fabozzi, *Fixed Income Mathematics*, 4th ed., ch. 4.
    .. [2] Grinold and Kahn, *Active Portfolio Management*, 2nd ed., ch. 16.
    """
    _check_columns(columns)
    expected = (len(market.days), len(columns))
    if held.shape != expected:
        msg = f"held has shape {held.shape}, expected {expected} (days x selected columns)"
        raise ValueError(msg)
    cols = list(columns)
    carry_roll, rates, dv01 = (
        market.carry_roll[:, cols],
        market.rates[:, cols],
        market.dv01[:, cols],
    )
    funding_rate = market.funding
    usable = (
        np.isfinite(market.total[:, cols])
        & np.isfinite(carry_roll)
        & np.isfinite(rates)
        & np.isfinite(dv01)
        & (dv01 > 0.0)
        & np.isfinite(funding_rate)[:, None]
    )
    safe_dv01 = np.where(usable, dv01, 1.0)
    notional = np.where(usable, held / safe_dv01, 0.0)
    carry_part = (notional * np.where(usable, carry_roll, 0.0)).sum(axis=1)
    rates_part = (notional * np.where(usable, rates, 0.0)).sum(axis=1)
    funding_part = notional.sum(axis=1) * np.where(np.isfinite(funding_rate), funding_rate, 0.0)
    change = np.abs(np.diff(held, axis=0, prepend=np.zeros((1, held.shape[1]))))
    cost_part = cost_bp * change.sum(axis=1)

    pnl = carry_part + rates_part - funding_part - cost_part
    parts = (pnl, carry_part, rates_part, funding_part, cost_part)
    for series in parts:
        series[-1] = math.nan
    return parts
