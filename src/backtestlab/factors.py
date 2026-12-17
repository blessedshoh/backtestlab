"""Trailing level, slope and curvature factors with monthly refits and no lookahead.

The factors are the first three principal components of daily yield changes (bondlab's
``curve_pca``), fitted on the ``window`` days ending on the first stored day of each month
and held until the next refit, so day *t* only ever uses days up to *t*.

References
----------
.. [1] Litterman, R. and Scheinkman, J. (1991), "Common Factors Affecting Bond Returns",
   *Journal of Fixed Income* 1(1), 54-61.
.. [2] Jolliffe, I. T., *Principal Component Analysis*, 2nd ed., Springer, 2002, §1.1
   (definition) and §2.1 (properties; the sign of a component is arbitrary).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from bondlab.risk.factors import MIN_OBSERVATIONS, YieldHistory, curve_pca
from numpy.typing import NDArray

from backtestlab.deadline import check_deadline
from backtestlab.market import MarketHistory
from backtestlab.universe import UNIVERSE

_FACTORS = 3
_OBSERVATIONS_PER_TENOR = 3
_BASIS_POINTS = 10_000.0
_PERCENT_TO_BP = 100.0

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class TrailingFactors:
    """Loadings and scores per day; ``nan`` before the first fit.

    ``loadings`` is ``D x 3 x M`` (level, slope, curvature by the ``M`` selected columns)
    and ``scores`` is ``D x 3``, in bp. Components beyond the number of columns are ``nan``.
    Equality is identity: compare the arrays with ``numpy.testing.assert_array_equal``.
    """

    loadings: Array
    scores: Array


def _small_pca(levels: Array) -> Array:
    r"""Return the loadings (3 x m, ``nan`` past ``m``) of a PCA with one or two tenors.

    The same method as bondlab's ``curve_pca``, which needs three tenors:

    .. math::
        \Delta Y = 10^4 (Y_t - Y_{t-1}), \quad X = \Delta Y - \overline{\Delta Y}, \quad
        S = \frac{X^\top X}{N - 1} = V \Lambda V^\top

    Signs: level loadings sum to a positive number, the slope loading is higher at the
    last tenor than at the first.
    """
    changes = _BASIS_POINTS * np.diff(levels, axis=0)
    centred = changes - changes.mean(axis=0)
    covariance = centred.T @ centred / (len(changes) - 1)
    _, vectors = np.linalg.eigh(covariance)
    vectors = vectors[:, ::-1]  # largest eigenvalue first
    m = levels.shape[1]
    out = np.full((_FACTORS, m), np.nan)
    for k in range(m):
        v = vectors[:, k]
        measure = float(v.sum()) if k == 0 else float(v[-1] - v[0])
        out[k] = v if measure >= 0.0 else -v
    return out


def _fit(market: MarketHistory, columns: tuple[int, ...], start: int, stop: int) -> Array:
    """Return the 3 x m loadings fitted on days ``start..stop-1`` of the selected columns."""
    levels = market.yields[start:stop][:, columns] / _PERCENT_TO_BP
    if len(columns) < _FACTORS:
        return _small_pca(levels)
    history = YieldHistory(
        days=market.days[start:stop],
        tenors=tuple(UNIVERSE[c] for c in columns),
        yields=tuple(tuple(float(x) for x in row) for row in levels),
    )
    pca = curve_pca(history)
    return np.asarray(pca.loadings[:_FACTORS], dtype=np.float64)


def _check(columns: tuple[int, ...], window: int) -> None:
    n = len(UNIVERSE)
    if not columns or list(columns) != sorted(set(columns)) or columns[0] < 0 or columns[-1] >= n:
        msg = f"columns must be non-empty, distinct, increasing and in 0..{n - 1}; got {columns}"
        raise ValueError(msg)
    minimum = max(MIN_OBSERVATIONS, _OBSERVATIONS_PER_TENOR * len(columns)) + 1
    if window < minimum:
        msg = (
            f"window {window} is too short for {len(columns)} column(s): "
            f"at least {minimum} days are needed (max(60, 3 per column) daily changes)"
        )
        raise ValueError(msg)


def trailing_factors(
    market: MarketHistory,
    columns: tuple[int, ...],
    window: int = 250,
    *,
    deadline: float | None = None,
) -> TrailingFactors:
    r"""Return level, slope and curvature loadings and scores, refitted monthly.

    A refit day is day *t* with ``t == 0`` or a different (year, month) from day *t-1*.
    The fit uses days *t-window+1..t* inclusive, and happens only if ``t + 1 >= window``
    and none of those days has a ``nan`` in the selected columns; otherwise the previous
    fit is kept. With :math:`y_t` the selected yields in percent, :math:`\bar y` the mean
    of the fit window's days (held with the fit) and :math:`v_k` the loading of factor
    *k*:

    .. math:: \mathrm{score}_{t,k} = 100\, v_k \cdot (y_t - \bar y)

    in bp. A day whose own yields have a ``nan`` in a selected column scores ``nan``. The
    PCA is of daily changes (bondlab's ``curve_pca``; for one or two columns the same
    formula), the scores use levels. With fewer than three columns, curvature is ``nan``;
    with one, slope too.

    Raises
    ------
    ValueError
        If ``columns`` is empty, repeated, unsorted or out of range, or ``window`` is below
        ``max(60, 3 * len(columns)) + 1``; the message names the values.
    RunTimeout
        If ``deadline`` (a ``time.monotonic()`` instant, or ``None`` for no limit) passes;
        it is checked before each monthly refit.

    References
    ----------
    .. [1] Litterman and Scheinkman (1991), *Journal of Fixed Income* 1(1), 54-61.
    .. [2] Jolliffe, *Principal Component Analysis*, 2nd ed., §1.1 and §2.1.
    """
    _check(columns, window)
    n_days = len(market.days)
    m = len(columns)
    loadings = np.full((n_days, _FACTORS, m), np.nan)
    scores = np.full((n_days, _FACTORS), np.nan)
    current: Array | None = None
    mean: Array | None = None
    for t in range(n_days):
        day, before = market.days[t], market.days[t - 1] if t else None
        is_refit = before is None or (day.year, day.month) != (before.year, before.month)
        if is_refit and t + 1 >= window:
            check_deadline(deadline)
            start = t + 1 - window
            block = market.yields[start : t + 1][:, columns]
            if not np.isnan(block).any():
                current = _fit(market, columns, start, t + 1)
                mean = block.mean(axis=0)
        if current is None or mean is None:
            continue
        loadings[t] = current
        row = market.yields[t, list(columns)]
        if not np.isnan(row).any():
            scores[t] = _PERCENT_TO_BP * (current @ (row - mean))
    return TrailingFactors(loadings=loadings, scores=scores)
