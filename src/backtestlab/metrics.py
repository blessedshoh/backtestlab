r"""Performance numbers for a backtest, over any window of days.

Only days with a finite P/L count (the last stored day has none), and only from the first
live day on: the first day with any non-zero held position. Earlier days are warm-up (a
formula such as ``ts_mean(yield, 2520)`` holds nothing until its window fills), and their
zero P/L would pull the mean and volatility toward zero without being a trading result.
Flat days after going live still count, since staying flat is then the strategy's choice.
Daily figures are annualised with 252 trading days.

References
----------
.. [1] Sharpe, W. F. (1994), "The Sharpe Ratio", *Journal of Portfolio Management* 21(1),
   49-58 (mean over standard deviation, annualised by :math:`\sqrt{252}`).
.. [2] Magdon-Ismail, M. and Atiya, A. (2004), "Maximum Drawdown", *Risk* 17(10), 99-102.
"""

import math
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from backtestlab.backtest import BOOK_DV01, BacktestResult

TRADING_DAYS = 252
_PARTS = ("carry_roll", "rates", "funding", "costs")

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Metrics:
    r"""Summary statistics of one window; dollars are $ of P/L, the book is $10,000 per bp.

    ``annual_pnl`` is the mean daily P/L times 252; ``annual_vol`` the standard deviation
    (ddof 1) times :math:`\sqrt{252}`; ``sharpe`` their ratio. ``max_drawdown`` is the
    largest fall of cumulative P/L from a peak to a later trough, as a positive number, and
    ``max_drawdown_days`` the trading days from that peak to that trough. ``turnover`` is
    the mean over days of :math:`\sum_i |\Delta held_i| \times 252 / book`;
    ``avg_abs_dv01`` the mean :math:`|held|` per selected maturity; ``pnl_by_year`` the P/L
    per calendar year; ``parts`` the totals of carry_roll, rates, funding and costs.
    ``annual_pnl``, ``annual_vol``, ``sharpe`` and ``turnover`` are ``nan`` when the window
    has no usable day (and ``annual_vol`` and ``sharpe`` with one day or zero volatility).
    """

    annual_pnl: float
    annual_vol: float
    sharpe: float
    max_drawdown: float
    max_drawdown_days: int
    turnover: float
    avg_abs_dv01: tuple[float, ...]
    pnl_by_year: tuple[tuple[int, float], ...]
    parts: tuple[tuple[str, float], ...]


@dataclass(frozen=True, slots=True)
class SplitMetrics:
    """The same statistics before the split date, from it onward, and over all days."""

    in_sample: Metrics
    out_of_sample: Metrics
    full: Metrics


@dataclass(frozen=True, slots=True)
class PnlStats:
    """Annualised P/L, Sharpe and maximum drawdown of one daily P/L series.

    ``sharpe`` is ``nan`` with fewer than 2 days or a constant series; ``annual_pnl`` is
    ``nan`` only for an empty series.
    """

    annual_pnl: float
    sharpe: float
    max_drawdown: float


def live_start(positions: Array) -> int | None:
    """Return the first row of ``positions`` with any non-zero entry, or ``None``.

    Rows before it are warm-up days: the strategy holds nothing yet.
    """
    live = np.flatnonzero((positions != 0.0).any(axis=1))
    return int(live[0]) if live.size else None


def pnl_stats(pnl: Array) -> PnlStats:
    r"""Return the statistics of a 1-D array of finite daily P/L.

    .. math::
        \text{annual\_pnl} = 252\,\bar p, \quad
        \text{sharpe} = \sqrt{252}\,\bar p / s, \quad
        s^2 = \tfrac{1}{n-1}\sum (p_d-\bar p)^2

    The Sharpe is ``nan`` when :math:`n < 2` or every :math:`p_d` is equal (then :math:`s`
    is 0, or a rounding residue such as 1e-17 when the values are not exact in binary, so
    the test is on the values themselves). Drawdown is the largest fall
    of the cumulative P/L :math:`C_k` from a peak to a later trough, with :math:`C_{-1} = 0`.
    Every Sharpe in the package comes from this function. See Sharpe [1] and Magdon-Ismail
    and Atiya [2].

    References
    ----------
    .. [1] Sharpe (1994), *Journal of Portfolio Management* 21(1), 49-58.
    .. [2] Magdon-Ismail and Atiya (2004), *Risk* 17(10), 99-102.
    """
    n = len(pnl)
    mean = float(pnl.mean()) if n else math.nan
    sd = float(pnl.std(ddof=1)) if n > 1 else math.nan
    constant = n < 2 or float(np.ptp(pnl)) == 0.0  # noqa: PLR2004 (a Sharpe needs 2 days)
    sharpe = math.nan if constant else mean * math.sqrt(TRADING_DAYS) / sd
    return PnlStats(
        annual_pnl=mean * TRADING_DAYS,
        sharpe=sharpe,
        max_drawdown=_drawdown(pnl)[0],
    )


def _drawdown(pnl: Array) -> tuple[float, int]:
    """Largest peak-to-trough fall of the cumulative P/L (with a leading 0) and its days.

    The peak is the last day at the high before the trough, so a flat plateau (a book that
    was flat, P/L exactly 0) does not count toward the duration.
    """
    cumulative = np.concatenate(([0.0], np.cumsum(pnl)))
    peak = np.maximum.accumulate(cumulative)
    fall = peak - cumulative
    trough = int(np.argmax(fall))
    if fall[trough] <= 0.0:
        return 0.0, 0
    peak_at = trough - int(np.argmax(cumulative[trough::-1] == peak[trough]))
    return float(fall[trough]), trough - peak_at


def _by_year(days: tuple[date, ...], pnl: Array) -> tuple[tuple[int, float], ...]:
    totals: dict[int, float] = {}
    for day, value in zip(days, pnl, strict=True):
        totals[day.year] = totals.get(day.year, 0.0) + float(value)
    return tuple(sorted(totals.items()))


def metrics(result: BacktestResult, start: date | None, end: date | None) -> Metrics:
    r"""Return the statistics of the live days with ``start <= day < end`` (``None`` is open).

    Days before the first live day (see :func:`live_start`) are excluded, so a long warm-up
    does not dilute the result; a book that is never live has no usable day and every
    statistic is ``nan``.

    With :math:`p_d` the daily P/L over the :math:`n` finite days of the window and
    :math:`\bar p` their mean:

    .. math::
        \text{annual\_pnl} = 252\,\bar p, \quad
        \text{vol} = \sqrt{252}\,s, \quad
        \text{sharpe} = \sqrt{252}\,\bar p / s, \quad
        s^2 = \tfrac{1}{n-1}\sum (p_d-\bar p)^2

    Drawdown is :math:`\max_{j \ge i}(C_i - C_j)` of the cumulative P/L
    :math:`C_k = \sum_{d \le k} p_d` with :math:`C_{-1} = 0`. Turnover is
    :math:`\tfrac{252}{n}\sum_d \sum_i |h_{d,i} - h_{d-1,i}| / 10{,}000` with
    :math:`h_{-1} = 0`. See Sharpe [1] and Magdon-Ismail and Atiya [2].

    References
    ----------
    .. [1] Sharpe (1994), *Journal of Portfolio Management* 21(1), 49-58.
    .. [2] Magdon-Ismail and Atiya (2004), *Risk* 17(10), 99-102.
    """
    held = result.positions
    change = np.abs(np.diff(held, axis=0, prepend=np.zeros((1, held.shape[1]))))
    inside = np.isfinite(result.pnl)
    first = live_start(held)
    inside[: len(inside) if first is None else first] = False
    for i, day in enumerate(result.days):
        if (start is not None and day < start) or (end is not None and day >= end):
            inside[i] = False
    pnl = result.pnl[inside]
    n = len(pnl)
    stats = pnl_stats(pnl)
    sd = float(pnl.std(ddof=1)) if n > 1 else math.nan
    vol = sd * math.sqrt(TRADING_DAYS) if sd > 0.0 else math.nan
    _, drawdown_days = _drawdown(pnl)
    turnover = (
        float(change[inside].sum(axis=1).mean()) * TRADING_DAYS / BOOK_DV01 if n else math.nan
    )
    avg_abs = (
        tuple(float(v) for v in np.abs(held[inside]).mean(axis=0))
        if n
        else (math.nan,) * held.shape[1]
    )
    days = tuple(d for d, keep in zip(result.days, inside, strict=True) if keep)
    parts = tuple((name, float(getattr(result, name)[inside].sum())) for name in _PARTS)
    return Metrics(
        annual_pnl=stats.annual_pnl,
        annual_vol=vol,
        sharpe=stats.sharpe,
        max_drawdown=stats.max_drawdown,
        max_drawdown_days=drawdown_days,
        turnover=turnover,
        avg_abs_dv01=avg_abs,
        pnl_by_year=_by_year(days, pnl),
        parts=parts,
    )


def split_metrics(result: BacktestResult) -> SplitMetrics:
    """Return the metrics before ``settings.split`` (in-sample), from it on, and overall.

    The split day itself is out-of-sample: in-sample is ``day < split``, out-of-sample is
    ``day >= split``.

    References
    ----------
    .. [1] Hastie, T., Tibshirani, R., Friedman, J., *The Elements of Statistical Learning*,
       2nd ed., Springer, 2009, sec. 7.2 (training and test periods).
    """
    split = result.settings.split
    return SplitMetrics(
        in_sample=metrics(result, None, split),
        out_of_sample=metrics(result, split, None),
        full=metrics(result, None, None),
    )
