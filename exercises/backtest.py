"""Exercise 3: the backtest's P/L indexing.

Fill in ``held_positions`` and ``daily_parts`` below, then check your work against the
engine's own tests (they call ``run``, which is written for you at the bottom):

    pytest exercises/test_backtest.py -m "not edge"    timing, parts and costs
    pytest exercises/test_backtest.py                  everything, including missing data

Rules of the game
-----------------
- Work from walkthroughs/03_backtest_and_traps.ipynb, not from the engine's source. Look at
  src/backtestlab/backtest.py only after your version passes.
- ``targets`` (the formula, hedged and sized) is done for you. Your part is *when* each
  position is held and *what it earns*: the place where most backtests go wrong.

Timing (the whole exercise rests on it)
---------------------------------------
- Row d of every market array is r(d): the return from the close of day d to the close
  of day d+1. The last row is ``nan`` (tomorrow is not known yet).
- The formula read on day t gives ``target[t]``. With delay k the position is held over
  r(t+k), so the position held over r(d) is ``held[d] = target[d - k]``, and 0 for the
  first k days.

Symbols
-------
h[d, i]   the DV01 held in maturity i over r(d), in $ per bp
n[d, i]   h[d, i] / dv01[d, i], the notional that DV01 implies ($ of bond)
c         cost_bp, a cost in bp of yield: changing the DV01 held by h $/bp costs c * h $
"""

import math  # noqa: F401
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from backtestlab.backtest import BOOK_DV01, BacktestResult, BacktestSettings
from backtestlab.factors import trailing_factors
from backtestlab.formula.evaluate import evaluate
from backtestlab.formula.parser import parse
from backtestlab.hedge import hedge
from backtestlab.market import MarketHistory
from backtestlab.sizing import size
from backtestlab.universe import UNIVERSE, select

Array = NDArray[np.float64]
SLOPE_HEDGE_MINIMUM = 3


def targets(market: MarketHistory, settings: BacktestSettings) -> tuple[tuple[int, ...], Array]:
    """Done for you. Return the selected columns and the ``D x M`` target DV01s in $ per bp.

    The formula is evaluated on the selected maturities, hedged (on trailing factors for
    ``parallel_slope``) and sized to a book of $10,000 per bp. Row t uses data up to day t.
    """
    columns = select(settings.tenors)
    labels = tuple(UNIVERSE[i].label for i in columns)
    raw = evaluate(parse(settings.formula), market, columns)
    factors = (
        trailing_factors(market, columns)
        if settings.hedge == "parallel_slope" and len(columns) >= SLOPE_HEDGE_MINIMUM
        else None
    )
    return columns, size(hedge(raw, settings.hedge, factors, labels), BOOK_DV01)


def held_positions(target: Array, delay: Literal[0, 1]) -> Array:
    """Return the positions held over each r(d): ``held[d] = target[d - delay]``.

    Rows before the first target (the first ``delay`` rows) are 0. The result has the
    same shape as ``target``; do not change ``target`` itself.
    """
    raise NotImplementedError("your turn: shift the targets by the delay")


def daily_parts(
    market: MarketHistory, columns: tuple[int, ...], held: Array, cost_bp: float
) -> tuple[Array, Array, Array, Array]:
    r"""Return the daily ``(carry_roll, rates, funding, costs)`` of the book, in $.

    With the selected columns of ``market.carry_roll``, ``market.rates`` and
    ``market.dv01``, and ``f[d]`` = ``market.funding[d]``:

    .. math::
        \text{carry\_roll}_d = \sum_i n_{d,i}\,\text{carry\_roll}_{d,i}, \quad
        \text{rates}_d = \sum_i n_{d,i}\,\text{rates}_{d,i}, \quad
        \text{funding}_d = f_d \sum_i n_{d,i}, \quad
        \text{costs}_d = c \sum_i |h_{d,i} - h_{d-1,i}|

    with :math:`n_{d,i} = h_{d,i} / \text{dv01}_{d,i}` and :math:`h_{-1} = 0`.

    - A cell counts on day d only if its ``total``, ``carry_roll``, ``rates`` and ``dv01``
      are all finite, its ``dv01`` is positive, and the day's ``funding`` is finite.
      Otherwise it adds exactly 0 to every part (``edge`` tests). The history fills in
      ``funding`` on a day without a 3-month yield (the last one published, over the
      day's gap), so in practice it is missing only before the first 3-month yield.
    - Costs depend on ``held`` only, whatever the data.
    - The last day of every part is ``nan``: its return is not known yet.
    """
    raise NotImplementedError("your turn: notional = held / dv01, then sum each part")


def run(market: MarketHistory, settings: BacktestSettings) -> BacktestResult:
    """Done for you. Glue: targets, then your timing, then your P/L parts."""
    columns, target = targets(market, settings)
    held = held_positions(target, settings.delay)
    carry_roll, rates, funding, costs = daily_parts(market, columns, held, settings.cost_bp)
    return BacktestResult(
        days=market.days,
        positions=held,
        pnl=carry_roll + rates - funding - costs,
        carry_roll=carry_roll,
        rates=rates,
        funding=funding,
        costs=costs,
        settings=settings,
    )
