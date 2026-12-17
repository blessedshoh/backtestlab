r"""Random strategies: the strategy's own positions, circularly shifted in time.

A strategy that knows nothing keeps its trading style (how long it holds, how big, how
often it flips) but has no link between its positions and the returns they earn. Rolling
the live positions around the calendar by a random offset keeps the style and breaks the
link. If the real strategy does not beat most of these shifted copies, its timing earned
no more than chance would.

References
----------
.. [1] Good, P., *Permutation, Parametric and Bootstrap Tests of Hypotheses*, 3rd ed.,
   Springer, 2005, ch. 3 (a test that compares the observed statistic with its value under
   random rearrangements of the time order).
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from backtestlab.backtest import BacktestResult, pnl_parts
from backtestlab.deadline import check_deadline
from backtestlab.market import MarketHistory
from backtestlab.metrics import live_start, pnl_stats
from backtestlab.universe import select

Array = NDArray[np.float64]

MAX_SHIFTS = 1000
"""At most this many random strategies (the spec's compute limit)."""


@dataclass(frozen=True, slots=True)
class ShiftResult:
    """Where the real strategy ranks among its circularly shifted copies.

    ``share_in_sample`` and ``share_out_of_sample`` are the share of shifted strategies the
    real one beat (ties count half), or ``nan`` when the period cannot be tested, in which
    case ``reason`` says why (it is empty otherwise). ``sharpes_in_sample`` and
    ``sharpes_out_of_sample`` hold the annualised Sharpe of each shift (``nan`` where
    undefined, and all ``nan`` for a period that cannot be tested); both are empty when
    no shift was run.
    """

    n_shifts: int
    share_in_sample: float
    share_out_of_sample: float
    sharpes_in_sample: Array
    sharpes_out_of_sample: Array
    reason: str


def _offsets(length: int, min_offset: int, n_shifts: int, seed: int) -> NDArray[np.int64]:
    """Draw ``n_shifts`` offsets uniformly from ``min_offset`` to ``length - min_offset``."""
    rng = np.random.default_rng(seed)
    return rng.integers(min_offset, length - min_offset, size=n_shifts, endpoint=True)


def _shifted_book(
    result: BacktestResult, market: MarketHistory, start: int, offset: int
) -> tuple[Array, tuple[Array, Array, Array, Array, Array]]:
    """Return the positions with the live segment rolled by ``offset``, and their P/L parts.

    The segment is ``positions[start : D-1]``, which ends before the last day (it has no
    P/L). Warm-up rows stay zero and the last row is kept as it was. The parts are those of
    :func:`backtestlab.backtest.pnl_parts` for the new positions, costs included.
    """
    end = len(market.days) - 1
    held = np.zeros_like(result.positions)
    held[start:end] = np.roll(result.positions[start:end], offset, axis=0)
    held[end:] = result.positions[end:]
    columns = select(result.settings.tenors)
    return held, pnl_parts(held, market, columns, result.settings.cost_bp)


def _share(real: float, shifted: Array) -> float:
    """Share of defined shifted Sharpes below ``real``, with ties counting half."""
    defined = shifted[np.isfinite(shifted)]
    if not len(defined):
        return math.nan
    return float((np.sum(defined < real) + 0.5 * np.sum(defined == real)) / len(defined))


def random_shifts(
    result: BacktestResult,
    market: MarketHistory,
    n_shifts: int = MAX_SHIFTS,
    seed: int = 0,
    min_offset: int = 252,
    *,
    deadline: float | None = None,
) -> ShiftResult:
    r"""Compare the strategy's Sharpe with that of circularly shifted copies of itself.

    With :math:`L` the length of the live segment ``positions[live_start : D-1]``, each of
    the ``n_shifts`` strategies (at most 1,000) rolls the segment by an offset
    :math:`k` drawn uniformly from :math:`\{m, \dots, L-m\}`, :math:`m` = ``min_offset``,
    so that :math:`h'_{s+j} = h_{s + (j-k) \bmod L}`. Warm-up rows stay zero and the new
    positions are re-priced with :func:`backtestlab.backtest.pnl_parts` (costs included).
    Each period's Sharpe (:func:`backtestlab.metrics.pnl_stats`) is taken on the same days
    as the real strategy's: its live days with a finite P/L, before the split for
    in-sample and from it for out-of-sample. The share is

    .. math::
        \text{share} = \frac{\#\{S_j < S\} + \tfrac12 \#\{S_j = S\}}{\#\{S_j \text{ defined}\}}

    so a tie counts half: a book that holds one constant position ties every shift and
    scores exactly 0.5, neither lucky nor unlucky. A period with fewer than
    :math:`2m` live days, or whose real Sharpe is undefined, gets ``nan`` and a reason
    rather than an error. Randomness is ``numpy.random.default_rng(seed)`` only. This is
    the permutation test on time order of Good [1], with a circular rather than a free
    permutation so that the strategy's holding pattern survives.

    ``deadline`` is an optional ``time.monotonic()`` instant, checked before each shifted
    strategy (:mod:`backtestlab.deadline`); ``None`` checks nothing and changes no number.

    Raises
    ------
    ValueError
        If ``n_shifts`` is not 1 to 1,000 or ``min_offset`` is not at least 1.
    RunTimeout
        If ``deadline`` passes before the last shifted strategy is priced.

    References
    ----------
    .. [1] Good, *Permutation, Parametric and Bootstrap Tests of Hypotheses*, 3rd ed.,
       Springer, 2005, ch. 3.
    """
    if not 1 <= n_shifts <= MAX_SHIFTS:
        msg = f"n_shifts must be from 1 to {MAX_SHIFTS}; got {n_shifts}"
        raise ValueError(msg)
    if min_offset < 1:
        msg = f"min_offset must be at least 1; got {min_offset}"
        raise ValueError(msg)
    start = live_start(result.positions)
    live = np.zeros(len(result.days), dtype=bool)
    if start is not None:
        live[start:] = True
    live &= np.isfinite(result.pnl)
    before = np.array([day < result.settings.split for day in result.days])
    periods = {"in-sample": live & before, "out-of-sample": live & ~before}

    reasons: list[str] = []
    real: dict[str, float] = {}
    for name, mask in periods.items():
        count = int(mask.sum())
        sharpe = pnl_stats(result.pnl[mask]).sharpe
        if count < 2 * min_offset:
            reasons.append(
                f"{name}: {count} live days, and shifting needs at least {2 * min_offset}"
            )
        elif math.isnan(sharpe):
            reasons.append(f"{name}: the strategy's Sharpe is undefined (constant P/L)")
        else:
            real[name] = sharpe

    empty: Array = np.empty(0)
    if not real or start is None:
        return ShiftResult(0, math.nan, math.nan, empty, empty, "; ".join(reasons))
    length = len(market.days) - 1 - start
    sharpes = {name: np.full(n_shifts, math.nan) for name in periods}
    for j, offset in enumerate(_offsets(length, min_offset, n_shifts, seed)):
        check_deadline(deadline)
        pnl = _shifted_book(result, market, start, int(offset))[1][0]
        for name in real:
            sharpes[name][j] = pnl_stats(pnl[periods[name]]).sharpe
    shares = {
        name: _share(real[name], sharpes[name]) if name in real else math.nan for name in periods
    }
    return ShiftResult(
        n_shifts=n_shifts,
        share_in_sample=shares["in-sample"],
        share_out_of_sample=shares["out-of-sample"],
        sharpes_in_sample=sharpes["in-sample"],
        sharpes_out_of_sample=sharpes["out-of-sample"],
        reason="; ".join(reasons),
    )
