"""Turn a formula tree into a days x maturities array of raw positions.

The tree is walked recursively; every node yields a ``D x M`` float64 array (``M`` selected
columns). Row *t* only reads data known on day *t*: yields up to *t*, and ``total`` and
``funding`` up to row *t-1* (``total[t]`` is r(t), the return to the close of *t+1*).
Arithmetic runs in a local ``numpy.errstate`` and every non-finite result becomes ``nan``,
so a flat cell is ``nan`` and never ``inf``. The text of a formula is never evaluated,
only this tree.

References
----------
.. [1] Kakushadze, Z. (2016), "101 Formulaic Alphas", *Wilmott* 2016(84):
   time-series operators (``ts_*``) look back along one series, cross-sectional ones
   (``rank``, ``zscore``, ``demean``) act across the instruments on one day.
.. [2] Kendall, M. G. and Gibbons, J. D., *Rank Correlation Methods*, 5th ed., Edward
   Arnold, 1990: tied values share the average of the ranks they span (mid-ranks).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from backtestlab.deadline import check_deadline
from backtestlab.factors import TrailingFactors, trailing_factors
from backtestlab.formula.tree import BinOp, Call, Neg, Node, Number, Ref
from backtestlab.market import MarketHistory
from backtestlab.universe import UNIVERSE

Array = NDArray[np.float64]

# Nominal maturities in years of the universe columns (3 Mo ... 10 Yr).
_MATURITIES: Array = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0])
_ONE_MONTH = 1.0 / 12.0
_PERCENT = 100.0
_BROADCAST = {"y3m": 0, "y2": 3, "y5": 5, "y10": 7}
_FACTORS = {"level": 0, "slope": 1, "curvature": 2}
_CHUNK_CELLS = 100_000
_MIN_POINTS = 2
_VARIANCE_FLOOR = 1e-4  # tau: a block-sum variance below tau * scale2 is recomputed exactly
_MEAN_CANCELLATION = 1e4  # a block-sum mean this much smaller than scale1 / w is recomputed
_DIRECT_WINDOW = 32  # up to here the windows are computed directly (exactly, and cheaply)
_TIME_OPERATORS = frozenset(
    {"delay", "delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank", "ts_sum"}
)
_CROSS_OPERATORS = frozenset({"rank", "zscore", "demean"})


@dataclass(frozen=True, slots=True, eq=False)
class _Context:
    market: MarketHistory
    columns: tuple[int, ...]
    factors: TrailingFactors | None
    deadline: float | None = None


def _clean(a: Array) -> Array:
    """Return ``a`` as float64 with every non-finite value replaced by ``nan``."""
    out = np.asarray(a, dtype=np.float64)
    return np.where(np.isfinite(out), out, np.nan)


def _check_columns(columns: tuple[int, ...]) -> None:
    n = len(UNIVERSE)
    if not columns or list(columns) != sorted(set(columns)) or columns[0] < 0 or columns[-1] >= n:
        msg = f"columns must be non-empty, distinct, increasing and in 0..{n - 1}; got {columns}"
        raise ValueError(msg)


def _references(node: Node) -> set[str]:
    if isinstance(node, Ref):
        return {node.name}
    if isinstance(node, Call):
        return set().union(*(_references(a) for a in node.args))
    if isinstance(node, Neg):
        return _references(node.operand)
    if isinstance(node, BinOp):
        return _references(node.left) | _references(node.right)
    return set()


def _rolldown(yields: Array, columns: tuple[int, ...]) -> Array:
    r"""Yield minus the yield one month shorter, interpolated linearly in nominal maturity.

    .. math:: \mathrm{rolldown}(m) = y(m) - y(m - 1/12)

    where :math:`y(m - 1/12)` is read off the day's finite stored yields (all eight
    tenors); ``nan`` when :math:`m - 1/12` lies outside their range (no extrapolation).
    """
    out = np.full((yields.shape[0], len(columns)), np.nan)
    target = _MATURITIES[list(columns)] - _ONE_MONTH
    for d in range(yields.shape[0]):
        row = yields[d]
        finite = np.isfinite(row)
        if finite.sum() < _MIN_POINTS:
            continue
        x, v = _MATURITIES[finite], row[finite]
        inside = (target >= x[0]) & (target <= x[-1])
        out[d] = np.where(inside, row[list(columns)] - np.interp(target, x, v), np.nan)
    return out


def _field(name: str, ctx: _Context) -> Array:
    market, cols = ctx.market, list(ctx.columns)
    shape = (len(market.days), len(cols))
    out: Array
    if name == "yield":
        out = market.yields[:, cols].copy()
    elif name == "returns":
        out = np.full(shape, np.nan)
        out[1:] = _PERCENT * (market.total[:-1, cols] - market.funding[:-1, None])
    elif name == "carry":
        out = market.yields[:, cols] - market.yields[:, [0]]
    elif name == "rolldown":
        out = _rolldown(market.yields, ctx.columns)
    elif name == "maturity":
        out = np.broadcast_to(_MATURITIES[cols], shape).copy()
    elif name in _BROADCAST:
        out = np.broadcast_to(market.yields[:, [_BROADCAST[name]]], shape).copy()
    elif ctx.factors is not None:
        out = np.broadcast_to(ctx.factors.scores[:, [_FACTORS[name]]], shape).copy()
    else:  # pragma: no cover - evaluate computes the factors when a tree names them
        msg = f"factor field {name!r} needs trailing factors"
        raise RuntimeError(msg)
    return out


def _unusable(x: Array, window: int) -> NDArray[np.bool_]:
    """Mark the cells whose trailing window is short or holds a ``nan``; O(D) by counting."""
    days, m = x.shape
    bad = np.ones((days, m), dtype=bool)
    if days >= window:
        counts = np.vstack([np.zeros((1, m), dtype=np.int64), np.cumsum(np.isnan(x), axis=0)])
        bad[window - 1 :] = (counts[window:] - counts[:-window]) > 0
    return bad


@dataclass(frozen=True, slots=True, eq=False)
class _Moments:
    """Window sums about each row's centre, with the size of the terms that made them.

    ``s1`` and ``s2`` are the sums of :math:`x-c` and :math:`(x-c)^2`; ``scale1`` is the sum of
    the absolute values of the terms of ``s1`` and ``scale2`` bounds those of
    :math:`S_2 - S_1^2/w`. A rounding error in ``s1`` is at most about ``gamma * scale1`` and
    in the variance numerator about ``3 * gamma * scale2``, with ``gamma = 2 w eps`` (it
    grows with the window).
    """

    s1: Array
    s2: Array
    centre: Array
    scale1: Array
    scale2: Array


def _window_moments(x: Array, window: int) -> _Moments:
    r"""Return the trailing-window sums of :math:`x-c` and :math:`(x-c)^2` and their scales.

    O(D) and accurate. The rows are cut into blocks of ``window`` rows. Each block has its own
    centre :math:`c`, the last finite value before the block (known before any of its rows),
    and prefix sums inside the block. A window ending in block *b* is a prefix of block *b* plus
    a suffix of block *b-1*; the suffix is moved to the centre of block *b* with
    :math:`\sum (x-c')=\sum (x-c)+nd` and :math:`\sum (x-c')^2=\sum (x-c)^2+2d\sum (x-c)+nd^2`,
    :math:`d=c-c'`. The centre is never more than about two windows of drift from the data,
    so the sums stay small and cancellation in :math:`S_2-S_1^2/w` stays near machine
    precision (a single global cumulative sum lost digits when the level wandered).
    Cells whose window is short or holds a ``nan`` are garbage; the caller masks them.
    """
    days, m = x.shape
    blocks = -(-days // window)
    finite = np.isfinite(x)
    rows = np.arange(days)[:, None]
    last = np.maximum.accumulate(np.where(finite, rows, -1), axis=0)  # last finite row so far
    filled = np.where(last >= 0, x[np.maximum(last, 0), np.arange(m)], 0.0)
    centre = filled[np.maximum(np.arange(blocks) * window - 1, 0)]  # (blocks, M)
    centre_rows = np.repeat(centre, window, axis=0)[:days]
    padded = np.zeros((blocks * window, m))
    padded[:days] = np.where(finite, x - centre_rows, 0.0)
    v = padded.reshape(blocks, window, m)
    prefix1, prefix2 = np.cumsum(v, axis=1), np.cumsum(v * v, axis=1)
    prefix_abs = np.cumsum(np.abs(v), axis=1)
    zero = np.zeros((blocks, 1, m))
    suffix1 = np.concatenate([np.flip(np.cumsum(np.flip(v, 1), axis=1), 1), zero], axis=1)
    suffix2 = np.concatenate([np.flip(np.cumsum(np.flip(v * v, 1), axis=1), 1), zero], axis=1)
    suffix_abs = np.concatenate([np.flip(np.cumsum(np.flip(np.abs(v), 1), axis=1), 1), zero], 1)
    # rows i of block b: the earlier block contributes its positions i+1..window-1
    tail1 = np.zeros_like(prefix1)
    tail2 = np.zeros_like(prefix2)
    tail1[1:] = suffix1[:-1, 1:]
    tail_abs = np.zeros_like(prefix1)
    tail_abs[1:] = suffix_abs[:-1, 1:]
    tail2[1:] = suffix2[:-1, 1:]
    shift = np.zeros((blocks, 1, m))
    shift[1:, 0] = centre[:-1] - centre[1:]
    count: Array = (window - 1 - np.arange(window, dtype=np.float64))[None, :, None]
    s1: Array = prefix1 + tail1 + count * shift
    s2: Array = prefix2 + tail2 + 2.0 * shift * tail1 + count * shift * shift
    scale1: Array = prefix_abs + tail_abs + count * np.abs(shift)
    scale2: Array = (
        prefix2
        + tail2
        + 2.0 * np.abs(shift) * tail_abs
        + count * shift * shift
        + scale1**2 / window
    )
    return _Moments(
        s1=s1.reshape(-1, m)[:days],
        s2=s2.reshape(-1, m)[:days],
        centre=centre_rows,
        scale1=scale1.reshape(-1, m)[:days],
        scale2=scale2.reshape(-1, m)[:days],
    )


def _constant_window(x: Array, window: int) -> NDArray[np.bool_]:
    """Mark the cells whose last ``window`` values are all exactly equal; O(D).

    A run of equal values is found from the last index where the value changed.
    """
    days = x.shape[0]
    index = np.arange(days)[:, None]
    changed = np.ones(x.shape, dtype=bool)
    changed[1:] = x[1:] != x[:-1]
    start = np.maximum.accumulate(np.where(changed, index, 0), axis=0)
    return (index - start + 1) >= window


def _from_windows(name: str, block: Array) -> Array:
    """``ts_sum``, ``ts_mean``, ``ts_std`` or ``ts_zscore`` of each window on the last axis.

    This is the definition, computed window by window. A window of exactly equal values gives
    the value itself as its mean, ``w`` times it as its sum and 0 as its standard deviation
    (so ``ts_zscore`` is ``nan``), whatever the rounding of a summation would say; equal
    windows therefore give equal, exactly constant outputs that later operators can recognise.
    """
    window = block.shape[-1]
    today = block[..., -1]
    constant = block.max(axis=-1) == block.min(axis=-1)
    if name == "ts_sum":
        return np.where(constant, window * today, block.sum(axis=-1))
    mean = np.where(constant, today, block.mean(axis=-1))
    if name == "ts_mean":
        return np.asarray(mean, dtype=np.float64)
    if window == 1:
        return np.full(today.shape, np.nan)
    std = np.where(constant, 0.0, block.std(axis=-1, ddof=1))
    if name == "ts_std":
        return np.asarray(std, dtype=np.float64)
    positive = std > 0.0
    return np.where(positive, (today - mean) / np.where(positive, std, 1.0), np.nan)


def _direct_operator(name: str, x: Array, window: int) -> Array:
    """Evaluate the four moment operators straight from each window (short windows)."""
    out = np.full(x.shape, np.nan)
    if x.shape[0] >= window:
        out[window - 1 :] = _from_windows(name, sliding_window_view(x, window, axis=0))
    return np.where(_unusable(x, window), np.nan, out)


def _recompute(name: str, x: Array, window: int, cells: NDArray[np.bool_]) -> Array:
    """Return the exact operator values at ``cells`` (``nan`` elsewhere), window by window."""
    out = np.full(x.shape, np.nan)
    step = max(1, _CHUNK_CELLS // window)
    for j in range(x.shape[1]):
        rows = np.flatnonzero(cells[:, j])
        if rows.size:
            views = sliding_window_view(np.ascontiguousarray(x[:, j]), window)  # (D-w+1, w)
            for lo in range(0, rows.size, step):
                chosen = rows[lo : lo + step]
                out[chosen, j] = _from_windows(name, views[chosen - window + 1])
    return out


def _moment_operator(name: str, x: Array, window: int) -> Array:
    r"""Evaluate ``ts_sum``, ``ts_mean``, ``ts_std`` or ``ts_zscore`` from block sums.

    O(D) for a well-conditioned cell, exact window by window for a suspect one.

    With :math:`S_1=\sum(x-c)` and :math:`S_2=\sum(x-c)^2` over the window (see
    ``_window_moments``), the sum is :math:`S_1+wc`, the mean :math:`S_1/w+c`, the sample
    variance :math:`(S_2-S_1^2/w)/(w-1)` (clipped at 0) and the z-score
    :math:`(x_t-c-S_1/w)/\sigma`. Windows of exactly equal values (decided by run length) are
    exact: the mean is the value, the sum ``w`` times it, the standard deviation 0.

    Conditioning. Let :math:`E_1` be the sum of the absolute values of the terms that make
    :math:`S_1` (prefix, suffix and the re-centring :math:`nd`) and :math:`E_2` that of the
    terms of :math:`N = S_2 - S_1^2/w` (including :math:`E_1^2/w`). The rounding error of the
    cumulative sums is at most :math:`\gamma E` with :math:`\gamma = 2 w \epsilon`
    (:math:`\epsilon = 2^{-52}`), which grows with the window (:math:`1.1 \times 10^{-12}`
    at :math:`w = 2520`), so :math:`N` is wrong by
    at most about :math:`3\gamma E_2` (:math:`\gamma E_2` from :math:`S_2`, :math:`2\gamma E_2`
    from :math:`S_1^2/w`).
    :math:`E_1, E_2` are sums of magnitudes, accurate to a relative :math:`\gamma` however
    much the signed sums cancel, so they can be trusted where :math:`S_1` and :math:`N` cannot.
    A cell with measured :math:`N \ge \tau E_2` (:math:`\tau = 10^{-4}`) has a true
    :math:`N` within :math:`3\gamma/\tau \le 3.4 \times 10^{-8}` of it, relatively; a cell
    below that, or
    with a negative :math:`N`, is suspect. For the mean and sum the absolute error is at most
    :math:`\gamma E_1/w`, so a cell with :math:`E_1/w > 10^4 |\mathrm{mean}|` is suspect
    (a measured mean off by that error still exceeds the limit, so no such cell passes).
    The z-score numerator has absolute error at most :math:`\gamma E_1`, over a standard
    deviation of at least :math:`\sqrt{\tau E_2/(w-1)}`. Suspect cells are recomputed
    exactly, so a spike or a stale centre after a ``nan`` gap costs time, not accuracy.
    """
    moments = _window_moments(x, window)
    s1, s2, centre = moments.s1, moments.s2, moments.centre
    constant = _constant_window(x, window)
    usable = ~_unusable(x, window)
    out: Array
    suspect: NDArray[np.bool_]
    if name in {"ts_sum", "ts_mean"}:
        mean = s1 / window + centre
        suspect = moments.scale1 / window > _MEAN_CANCELLATION * np.abs(mean)
        out = np.where(constant, x, mean)
        if name == "ts_sum":
            out = np.where(constant, window * x, s1 + window * centre)
    else:
        numerator = s2 - s1 * s1 / window
        suspect = numerator < _VARIANCE_FLOOR * moments.scale2
        std = np.where(constant, 0.0, np.sqrt(np.maximum(numerator / (window - 1), 0.0)))
        if name == "ts_std":
            out = std
        else:  # ts_zscore
            positive = std > 0.0
            today = np.where(np.isfinite(x), x - centre, 0.0)
            out = np.where(positive, (today - s1 / window) / np.where(positive, std, 1.0), np.nan)
    suspect &= usable & ~constant
    out = np.where(usable, out, np.nan)
    if suspect.any():
        out = np.where(suspect, _recompute(name, x, window, suspect), out)
    return out


def _rank_operator(x: Array, window: int) -> Array:
    r"""``ts_rank``: where today's value stands in its window, from 0 to 1.

    With :math:`L` values below today's, :math:`G` above and :math:`w` in the window,
    :math:`(L + (E - 1)/2)/(w - 1) = (L - G + w - 1)/(2(w - 1))` since :math:`E = w - L - G`
    (ties get their average rank); 0.5 when :math:`w = 1`. Two comparison passes over each window.
    """
    days, m = x.shape
    out = np.full((days, m), np.nan)
    if days >= window:
        if window == 1:
            out[:] = 0.5
        else:
            step = max(1, _CHUNK_CELLS // window)
            for j in range(m):  # a column at a time: its windows are contiguous in memory
                views = sliding_window_view(np.ascontiguousarray(x[:, j]), window)  # (D-w+1, w)
                for lo in range(0, views.shape[0], step):
                    block = views[lo : lo + step]
                    today = block[:, -1:]
                    balance = np.count_nonzero(block < today, axis=-1) - np.count_nonzero(
                        block > today, axis=-1
                    )
                    out[window - 1 + lo : window - 1 + lo + block.shape[0], j] = (
                        balance + window - 1
                    ) / (2.0 * (window - 1))
    return np.where(_unusable(x, window), np.nan, out)


def _delay(x: Array, window: int) -> Array:
    out = np.full(x.shape, np.nan)
    if window < x.shape[0]:
        out[window:] = x[:-window]
    return out


def _time_operator(name: str, x: Array, window: int) -> Array:
    if name == "ts_rank":
        return _rank_operator(x, window)
    if name in {"ts_sum", "ts_mean", "ts_std", "ts_zscore"}:
        direct = window <= _DIRECT_WINDOW
        return _direct_operator(name, x, window) if direct else _moment_operator(name, x, window)
    delayed = _delay(x, window)
    return delayed if name == "delay" else x - delayed  # delta


def _cross_operator(name: str, x: Array) -> Array:
    """``rank``, ``zscore`` or ``demean`` along each row over its finite values."""
    finite = np.isfinite(x)
    count = finite.sum(axis=1)
    filled = np.where(finite, x, 0.0)
    mean = filled.sum(axis=1) / np.maximum(count, 1)
    if name == "demean":
        return np.where(finite, x - mean[:, None], np.nan)
    if name == "zscore":
        dev = np.where(finite, x - mean[:, None], 0.0)
        std = np.sqrt((dev**2).sum(axis=1) / np.maximum(count - 1, 1))
        high = np.where(finite, x, -np.inf).max(axis=1)
        low = np.where(finite, x, np.inf).min(axis=1)
        constant = (high == low)[:, None]
        scaled = dev / np.where(std > 0.0, std, 1.0)[:, None]
        return np.where(finite, np.where(constant, 0.0, scaled), np.nan)
    both = finite[:, :, None] & finite[:, None, :]
    less = (both & (x[:, None, :] < x[:, :, None])).sum(axis=2)
    equal = (both & (x[:, None, :] == x[:, :, None])).sum(axis=2)
    position = less + (equal - 1) / 2.0
    ranked = position / np.maximum(count - 1, 1)[:, None]
    return np.where(finite, np.where(count[:, None] == 1, 0.5, ranked), np.nan)


def _elementwise(name: str, args: list[Array]) -> Array:
    if name == "abs":
        return np.abs(args[0])
    if name == "sign":
        return np.sign(args[0])
    if name == "log":
        return np.log(args[0])
    if name == "min":
        return np.minimum(args[0], args[1])
    if name == "max":
        return np.maximum(args[0], args[1])
    condition, then, otherwise = args  # if
    return np.where(np.isnan(condition), np.nan, np.where(condition != 0.0, then, otherwise))


def _binary(op: str, left: Array, right: Array) -> Array:
    if op == "+":
        return left + right
    if op == "-":
        return left - right
    if op == "*":
        return left * right
    if op == "/":
        return left / right
    comparisons = {
        "<": left < right,
        ">": left > right,
        "<=": left <= right,
        ">=": left >= right,
        "==": left == right,
        "!=": left != right,
    }
    result = comparisons[op].astype(np.float64)
    return np.where(np.isnan(left) | np.isnan(right), np.nan, result)


def _call(node: Call, ctx: _Context) -> Array:
    if node.name in _TIME_OPERATORS:
        window_node = node.args[1]
        if not isinstance(window_node, Number):  # the parser guarantees a literal
            msg = f"{node.name} needs an integer literal window"
            raise TypeError(msg)
        return _time_operator(node.name, _walk(node.args[0], ctx), int(window_node.value))
    values = [_walk(a, ctx) for a in node.args]
    if node.name in _CROSS_OPERATORS:
        return _cross_operator(node.name, values[0])
    return _elementwise(node.name, values)


def _walk(node: Node, ctx: _Context) -> Array:
    check_deadline(ctx.deadline)  # before every node, so an overrun is one operator's time
    if isinstance(node, Number):
        return np.full((len(ctx.market.days), len(ctx.columns)), node.value)
    if isinstance(node, Ref):
        out = _field(node.name, ctx)
    elif isinstance(node, Neg):
        out = -_walk(node.operand, ctx)
    elif isinstance(node, BinOp):
        out = _binary(node.op, _walk(node.left, ctx), _walk(node.right, ctx))
    else:
        out = _call(node, ctx)
    return _clean(out)


def evaluate(
    tree: Node,
    market: MarketHistory,
    columns: tuple[int, ...],
    *,
    deadline: float | None = None,
) -> Array:
    r"""Evaluate ``tree`` on ``market`` for the selected ``columns``: a ``D x len(columns)`` array.

    Row *t* uses data up to day *t* only. Fields (per column): ``yield`` in percent;
    ``returns`` = :math:`100\,(\mathrm{total}_{t-1} - \mathrm{funding}_{t-1})`, the excess
    return over cash of r(t-1), known at *t* (``total`` and ``funding`` are fractions);
    ``carry`` = yield minus the 3 Mo yield; ``rolldown`` = :math:`y(m) - y(m-1/12)`
    with the second yield interpolated linearly in nominal maturity over that day's finite
    stored yields (``nan`` outside their range); ``maturity`` in nominal years
    (0.25 ... 10); ``y3m``, ``y2``, ``y5``, ``y10`` broadcast; ``level``, ``slope``,
    ``curvature`` the trailing PCA scores of the selected columns, broadcast.

    Time operators look back over a window of *w* days ending today and are ``nan`` until
    *w* days exist or if any input in the window is ``nan``; ``ts_std`` and ``ts_zscore``
    use :math:`\sqrt{\sum (x-\bar x)^2/(w-1)}`; ``ts_rank`` and ``rank`` give
    :math:`(\#\{x_j<x\} + (\#\{x_j=x\}-1)/2)/(n-1)` (0.5 when *n* is 1). Cross operators
    act along each row over the finite selected columns; ``zscore`` uses ddof 1 and gives 0
    when all values are equal. Comparisons give 1.0 or 0.0. Division by zero and any
    non-finite result are ``nan``.

    ``deadline`` is an optional ``time.monotonic()`` instant, checked before every node
    (see :mod:`backtestlab.deadline`); ``None`` checks nothing and changes no number.

    Raises
    ------
    ValueError
        If ``columns`` is empty, repeated, unsorted or outside the universe.
    RunTimeout
        If ``deadline`` passes before the last node is evaluated.

    References
    ----------
    .. [1] Kakushadze (2016), "101 Formulaic Alphas", *Wilmott* 84: time-series and
       cross-sectional operators.
    .. [2] Kendall and Gibbons, *Rank Correlation Methods*, 5th ed.: mid-ranks.
    """
    return evaluate_with_factors(tree, market, columns, None, deadline=deadline)


def uses_factors(tree: Node) -> bool:
    """Return whether ``tree`` names a factor field (``level``, ``slope`` or ``curvature``)."""
    return bool(_references(tree) & set(_FACTORS))


def evaluate_with_factors(
    tree: Node,
    market: MarketHistory,
    columns: tuple[int, ...],
    factors: TrailingFactors | None,
    *,
    deadline: float | None = None,
) -> Array:
    """Return :func:`evaluate` of ``tree``, reading factor fields from ``factors`` if given.

    ``factors`` must be ``trailing_factors(market, columns)`` (default window), computed
    once by a caller that evaluates many trees on the same market and columns; with
    ``None`` they are computed here when the tree names a factor field. The result is
    bit-identical to :func:`evaluate`, whose formulas and sources apply unchanged.

    Raises
    ------
    ValueError
        If ``columns`` is empty, repeated, unsorted or outside the universe, or if
        ``factors`` does not have one row per day and one loading per column (naming both
        shapes).
    RunTimeout
        If ``deadline`` (a ``time.monotonic()`` instant, or ``None`` for no limit) passes
        before the last node is evaluated.
    """
    _check_columns(columns)
    if factors is None:
        if uses_factors(tree):
            factors = trailing_factors(market, columns, deadline=deadline)
    else:
        expected = (len(market.days), 3, len(columns))
        if factors.loadings.shape != expected or factors.scores.shape != expected[:2]:
            msg = (
                f"factors have loadings {factors.loadings.shape} and scores "
                f"{factors.scores.shape}, expected {expected} and {expected[:2]} "
                "(days x 3 x selected columns)"
            )
            raise ValueError(msg)
    with np.errstate(all="ignore"):
        return _walk(tree, _Context(market, columns, factors, deadline))
