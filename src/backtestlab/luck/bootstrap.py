r"""The stationary bootstrap of one period's daily P/L, with the Politis-White block length.

Resampling whole blocks of consecutive days keeps the P/L's autocorrelation that an iid
resample would destroy. Block lengths are geometric with mean ``mean_block``, so the
resampled series is stationary [1]; the mean block is chosen by the rule of [2] as
corrected in [3]. Each resampled path gives an annual P/L, a Sharpe and a maximum drawdown
(all from :func:`backtestlab.metrics.pnl_stats`), and their 5th, 50th and 95th percentiles
across paths show how much of the result one particular ordering of days could explain.

References
----------
.. [1] Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap", *Journal of the
   American Statistical Association* 89(428), 1303-1313.
.. [2] Politis, D. N. and White, H. (2004), "Automatic Block-Length Selection for the
   Dependent Bootstrap", *Econometric Reviews* 23(1), 53-70.
.. [3] Patton, A., Politis, D. N. and White, H. (2009), "Correction to 'Automatic
   Block-Length Selection for the Dependent Bootstrap'", *Econometric Reviews* 28(4),
   372-375.
"""

import itertools
import math
from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray

from backtestlab.deadline import check_deadline
from backtestlab.metrics import pnl_stats

Array = NDArray[np.float64]

MAX_PATHS = 1000
"""At most this many bootstrap paths (the spec's compute limit)."""

_CHUNK = 100
_QUANTILES = (5.0, 50.0, 95.0)


@dataclass(frozen=True, slots=True)
class Percentiles:
    """The 5th, 50th and 95th percentiles of one statistic across bootstrap paths."""

    p5: float
    p50: float
    p95: float


_UNDEFINED = Percentiles(math.nan, math.nan, math.nan)


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    """Percentiles of annual P/L, Sharpe and drawdown over resampled paths, and a band.

    ``band`` has one row per day of ``band_days`` (the last day of each month) and three
    columns: the 5th, 50th and 95th percentiles of the cumulative P/L on that day. With too
    few days every number is ``nan``, ``n_paths`` is 0 and ``reason`` says why; otherwise
    ``reason`` is empty.
    """

    n_paths: int
    mean_block: float
    sharpe: Percentiles
    annual_pnl: Percentiles
    max_drawdown: Percentiles
    band_days: tuple[date, ...]
    band: Array
    reason: str


def stationary_indices(
    n: int, mean_block: float, n_paths: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    r"""Return ``n_paths`` rows of ``n`` resampled day indices (the stationary bootstrap).

    With :math:`p = 1/\text{mean\_block}`, each path starts at a uniform index
    :math:`I_0 \sim U\{0..n-1\}`, and

    .. math::
        I_{t} = \begin{cases} (I_{t-1} + 1) \bmod n & \text{with probability } 1 - p \\
        U\{0..n-1\} & \text{with probability } p \end{cases}

    so blocks have geometric lengths with mean ``mean_block`` and wrap from the last day to
    the first. See Politis and Romano [1], section 2.

    References
    ----------
    .. [1] Politis and Romano (1994), *JASA* 89(428), 1303-1313.
    """
    if n < 1:
        msg = f"n must be at least 1 day, got {n}"
        raise ValueError(msg)
    if not (math.isfinite(mean_block) and mean_block >= 1.0):
        msg = f"mean_block must be a finite number of at least 1, got {mean_block}"
        raise ValueError(msg)
    if n_paths < 0:
        msg = f"n_paths must be at least 0, got {n_paths}"
        raise ValueError(msg)
    fresh = rng.integers(0, n, size=(n_paths, n), dtype=np.int64)
    starts_block = rng.random((n_paths, n)) < 1.0 / mean_block
    starts_block[:, 0] = True
    steps = np.arange(n, dtype=np.int64)
    block_start = np.maximum.accumulate(np.where(starts_block, steps, 0), axis=1)
    first = np.take_along_axis(fresh, block_start, axis=1)
    return (first + (steps - block_start)) % n


def _autocovariance(centred: Array, lag: int) -> float:
    r""":math:`\hat R(k) = \frac1n \sum_{t=0}^{n-1-k} c_t c_{t+k}`, which is 0 for k >= n."""
    n = len(centred)
    if lag >= n:
        return 0.0
    return float(centred[: n - lag] @ centred[lag:]) / n


def optimal_block_length(x: Array) -> float:
    r"""Return the stationary bootstrap's mean block length for the series ``x``.

    With :math:`n = \operatorname{len}(x)`, :math:`\hat R(k)` the sample autocovariance
    (divisor :math:`n`) and :math:`\hat\rho(k) = \hat R(k) / \hat R(0)`:

    - :math:`K = \max(5, \lceil\sqrt{\log_{10} n}\rceil)` and :math:`c = 2`;
    - :math:`\hat m` is the smallest :math:`m \ge 1` with
      :math:`|\hat\rho(m+j)| < c\sqrt{\log_{10} n / n}` for every :math:`j = 1..K`;
    - :math:`M = \min(2\hat m, \lfloor n/2 \rfloor)`;
    - :math:`\lambda(t) = 1` for :math:`|t| \le \tfrac12`, :math:`2(1-|t|)` for
      :math:`\tfrac12 < |t| \le 1`, and 0 beyond (the flat-top window);
    - :math:`\hat G = \sum_{|k| \le M} \lambda(k/M)\,|k|\,\hat R(k)`,
      :math:`\hat g = \sum_{|k| \le M} \lambda(k/M)\,\hat R(k)` and :math:`\hat D = 2\hat g^2`;
    - :math:`b = (2\hat G^2/\hat D)^{1/3} n^{1/3}`, clipped to
      :math:`[1, \min(3\sqrt n, n/3)]`.

    A series whose values are all equal has no dependence to keep and gives 1; so does
    :math:`\hat g = 0` with :math:`\hat G = 0`, while :math:`\hat g = 0` alone gives the
    upper clip. See Politis and White [2], with :math:`\hat D` for the stationary bootstrap
    as corrected by Patton, Politis and White [3].

    References
    ----------
    .. [1] Politis and Romano (1994), *JASA* 89(428), 1303-1313.
    .. [2] Politis and White (2004), *Econometric Reviews* 23(1), 53-70.
    .. [3] Patton, Politis and White (2009), *Econometric Reviews* 28(4), 372-375.
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if x.ndim != 1 or n == 0:
        msg = f"x must be a non-empty 1-D series, got shape {x.shape}"
        raise ValueError(msg)
    if not np.isfinite(x).all():
        at = int(np.flatnonzero(~np.isfinite(x))[0])
        msg = f"x must be finite, found {x[at]} at index {at}"
        raise ValueError(msg)
    if float(np.ptp(x)) == 0.0:
        return 1.0
    centred = x - x.mean()
    variance = _autocovariance(centred, 0)
    big_k = max(5, math.ceil(math.sqrt(math.log10(n))))
    bound = 2.0 * math.sqrt(math.log10(n) / n)
    correlations: list[float] = [1.0]

    def rho(lag: int) -> float:
        while len(correlations) <= lag:
            correlations.append(_autocovariance(centred, len(correlations)) / variance)
        return correlations[lag]

    # rho(k) is 0 for k >= n, so the search stops by m = n - 1 at the latest.
    m_hat = 1
    while not all(abs(rho(m_hat + j)) < bound for j in range(1, big_k + 1)):
        m_hat += 1
    big_m = min(2 * m_hat, n // 2)
    big_g = 0.0
    small_g = variance
    for k in range(1, big_m + 1):
        t = k / big_m
        weight = 1.0 if t <= 0.5 else 2.0 * (1.0 - t)  # noqa: PLR2004 (the window's kink)
        r_k = _autocovariance(centred, k)
        big_g += 2.0 * weight * k * r_k
        small_g += 2.0 * weight * r_k
    upper = min(3.0 * math.sqrt(n), n / 3.0)
    if small_g == 0.0:
        return max(1.0, upper) if big_g != 0.0 else 1.0
    big_d = 2.0 * small_g**2
    b = math.cbrt(2.0 * big_g**2 / big_d * n)
    return max(1.0, min(b, upper))


def _percentiles(values: Array) -> Percentiles:
    """Percentiles over the paths where the statistic is defined (``nan`` if none is)."""
    defined = values[~np.isnan(values)]
    if defined.size == 0:
        return _UNDEFINED
    p5, p50, p95 = np.percentile(defined, _QUANTILES)
    return Percentiles(float(p5), float(p50), float(p95))


def _month_ends(days: tuple[date, ...]) -> NDArray[np.int64]:
    """Positions of the last day of each calendar month in the (increasing) ``days``."""
    ends = [
        i
        for i, day in enumerate(days)
        if i == len(days) - 1 or (days[i + 1].year, days[i + 1].month) != (day.year, day.month)
    ]
    return np.asarray(ends, dtype=np.int64)


def _check(pnl: Array, days: tuple[date, ...], n_paths: int, mean_block: float | None) -> None:
    if not 1 <= n_paths <= MAX_PATHS:
        msg = f"n_paths must be from 1 to {MAX_PATHS}, got {n_paths}"
        raise ValueError(msg)
    if pnl.ndim != 1 or len(pnl) != len(days):
        msg = f"pnl must be 1-D with one value per day: shape {pnl.shape}, {len(days)} days"
        raise ValueError(msg)
    if not np.isfinite(pnl).all():
        at = int(np.flatnonzero(~np.isfinite(pnl))[0])
        msg = f"pnl must be finite, found {pnl[at]} on {days[at]}"
        raise ValueError(msg)
    for before, after in itertools.pairwise(days):
        if after <= before:
            msg = f"days must be strictly increasing, but {after} follows {before}"
            raise ValueError(msg)
    if mean_block is not None and not (math.isfinite(mean_block) and mean_block >= 1.0):
        msg = f"mean_block must be a finite number of at least 1, got {mean_block}"
        raise ValueError(msg)


def bootstrap(
    pnl: Array,
    days: tuple[date, ...],
    n_paths: int = 1000,
    seed: int = 0,
    mean_block: float | None = None,
    *,
    deadline: float | None = None,
) -> BootstrapResult:
    r"""Resample one period's live P/L and return the spread of its statistics.

    ``pnl`` is the finite daily P/L of the period's live days and ``days`` their dates.
    Each of the ``n_paths`` paths (at most 1,000) is :math:`p_{I_0}, \dots, p_{I_{n-1}}`
    with :math:`I` from :func:`stationary_indices` with ``mean_block`` (by default
    :func:`optimal_block_length` of ``pnl``), and gives :math:`252\,\bar p`, the Sharpe
    :math:`\sqrt{252}\,\bar p / s` and the maximum drawdown of
    :func:`backtestlab.metrics.pnl_stats`. Each :class:`Percentiles` is taken over the
    paths where that statistic is defined (a path of constant P/L has no Sharpe); the band
    is the percentiles of the cumulative P/L :math:`\sum_{d \le k} p_{I_d}` on the last day
    of each month. Randomness is ``numpy.random.default_rng(seed)`` only, and paths are
    drawn 100 at a time, so the same inputs and seed give bit-identical results.

    With fewer than 2 days nothing can be resampled: every number is ``nan`` and ``reason``
    says why. See Politis and Romano [1], Politis and White [2] and Patton, Politis and
    White [3].

    ``deadline`` is an optional ``time.monotonic()`` instant, checked before each chunk of
    100 paths (:mod:`backtestlab.deadline`); ``None`` checks nothing and changes no number.

    Raises
    ------
    RunTimeout
        If ``deadline`` passes before the last chunk of paths is drawn.

    References
    ----------
    .. [1] Politis and Romano (1994), *JASA* 89(428), 1303-1313.
    .. [2] Politis and White (2004), *Econometric Reviews* 23(1), 53-70.
    .. [3] Patton, Politis and White (2009), *Econometric Reviews* 28(4), 372-375.
    """
    pnl = np.asarray(pnl, dtype=np.float64)
    _check(pnl, days, n_paths, mean_block)
    n = len(pnl)
    if n < 2:  # noqa: PLR2004 (two days are the least a resample can reorder)
        return BootstrapResult(
            n_paths=0,
            mean_block=math.nan,
            sharpe=_UNDEFINED,
            annual_pnl=_UNDEFINED,
            max_drawdown=_UNDEFINED,
            band_days=(),
            band=np.empty((0, 3)),
            reason=f"the bootstrap needs at least 2 live days, and this period has {n}",
        )
    block = optimal_block_length(pnl) if mean_block is None else mean_block
    rng = np.random.default_rng(seed)
    ends = _month_ends(days)
    sharpe = np.empty(n_paths)
    annual = np.empty(n_paths)
    drawdown = np.empty(n_paths)
    at_ends = np.empty((n_paths, len(ends)))
    for start in range(0, n_paths, _CHUNK):
        check_deadline(deadline)
        count = min(_CHUNK, n_paths - start)
        paths = pnl[stationary_indices(n, block, count, rng)]
        for row, path in enumerate(paths):
            stats = pnl_stats(path)
            sharpe[start + row] = stats.sharpe
            annual[start + row] = stats.annual_pnl
            drawdown[start + row] = stats.max_drawdown
        at_ends[start : start + count] = np.cumsum(paths, axis=1)[:, ends]
    band = np.percentile(at_ends, _QUANTILES, axis=0).T
    return BootstrapResult(
        n_paths=n_paths,
        mean_block=block,
        sharpe=_percentiles(sharpe),
        annual_pnl=_percentiles(annual),
        max_drawdown=_percentiles(drawdown),
        band_days=tuple(days[i] for i in ends),
        band=band,
        reason="",
    )
