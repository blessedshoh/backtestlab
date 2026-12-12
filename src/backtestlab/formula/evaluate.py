"""Turn a formula tree into a days x maturities array of raw positions.

The tree is walked recursively; every node yields a ``D x M`` float64 array (``M`` selected
columns). Row *t* only reads data known on day *t*: yields up to *t*, and ``total`` up to
row *t-1* (``total[t]`` is r(t), the return to the close of *t+1*). Arithmetic runs in a
local ``numpy.errstate`` and every non-finite result becomes ``nan``, so a flat cell is
``nan`` and never ``inf``. The text of a formula is never evaluated, only this tree.

References
----------
.. [1] WorldQuant, *Alpha expression language*: ``ts_*`` operators look back along one
   series, cross operators (``rank``, ``zscore``, ``demean``) act across the instruments.
.. [2] Hyndman, R. J. and Fan, Y. (1996), "Sample Quantiles in Statistical Packages",
   *The American Statistician* 50(4), 361-365: ranks with ties given their average.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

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
_CHUNK_CELLS = 2_000_000
_MIN_POINTS = 2
_TIME_OPERATORS = frozenset(
    {"delay", "delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank", "ts_sum"}
)
_CROSS_OPERATORS = frozenset({"rank", "zscore", "demean"})


@dataclass(frozen=True, slots=True, eq=False)
class _Context:
    market: MarketHistory
    columns: tuple[int, ...]
    factors: TrailingFactors | None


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
        out[1:] = _PERCENT * market.total[:-1, cols]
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


def _rolling(x: Array, window: int, fn: Callable[[Array], Array]) -> Array:
    """Apply ``fn`` to each trailing window; ``nan`` while short or if it holds a ``nan``."""
    days, m = x.shape
    out = np.full((days, m), np.nan)
    if days < window:
        return out
    views = sliding_window_view(x, window, axis=0)  # (D - w + 1, M, w)
    step = max(1, _CHUNK_CELLS // (m * window))
    for lo in range(0, views.shape[0], step):
        block = views[lo : lo + step]
        value = fn(block)
        value[np.isnan(block).any(axis=-1)] = np.nan
        out[window - 1 + lo : window - 1 + lo + block.shape[0]] = value
    return out


def _std(block: Array) -> Array:
    """Sample standard deviation (ddof=1) of each window; exactly 0 for a constant window."""
    w = block.shape[-1]
    if w == 1:
        return np.full(block.shape[:-1], np.nan)
    std = block.std(axis=-1, ddof=1)
    return np.where(block.max(axis=-1) == block.min(axis=-1), 0.0, std)


def _zscore_window(block: Array) -> Array:
    std = _std(block)
    mean = block.mean(axis=-1)
    return np.where(std > 0.0, (block[..., -1] - mean) / np.where(std > 0.0, std, 1.0), np.nan)


def _rank_window(block: Array) -> Array:
    """Average-rank percentile of today's value among the window, in 0..1 (0.5 if w = 1)."""
    w = block.shape[-1]
    if w == 1:
        return np.full(block.shape[:-1], 0.5)
    cur = block[..., -1:]
    less = (block < cur).sum(axis=-1)
    equal = (block == cur).sum(axis=-1)
    percentile: Array = (less + (equal - 1) / 2.0) / (w - 1)
    return percentile


def _delay(x: Array, window: int) -> Array:
    out = np.full(x.shape, np.nan)
    if window < x.shape[0]:
        out[window:] = x[:-window]
    return out


def _time_operator(name: str, x: Array, window: int) -> Array:
    rolling: dict[str, Callable[[Array], Array]] = {
        "ts_mean": lambda b: b.mean(axis=-1),
        "ts_sum": lambda b: b.sum(axis=-1),
        "ts_std": _std,
        "ts_zscore": _zscore_window,
        "ts_rank": _rank_window,
    }
    if name in rolling:
        return _rolling(x, window, rolling[name])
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


def evaluate(tree: Node, market: MarketHistory, columns: tuple[int, ...]) -> Array:
    r"""Evaluate ``tree`` on ``market`` for the selected ``columns``: a ``D x len(columns)`` array.

    Row *t* uses data up to day *t* only. Fields (per column): ``yield`` in percent;
    ``returns`` = :math:`100\,\mathrm{total}_{t-1}` (``total`` is a fraction, r(t-1) is known
    at *t*); ``carry`` = yield minus the 3 Mo yield; ``rolldown`` = :math:`y(m) - y(m-1/12)`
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

    Raises
    ------
    ValueError
        If ``columns`` is empty, repeated, unsorted or outside the universe.

    References
    ----------
    .. [1] WorldQuant, *Alpha expression language*: time-series and cross-sectional operators.
    .. [2] Hyndman and Fan (1996), *The American Statistician* 50(4): ranks with ties.
    """
    _check_columns(columns)
    names = _references(tree)
    factors = trailing_factors(market, columns) if names & set(_FACTORS) else None
    with np.errstate(all="ignore"):
        return _walk(tree, _Context(market, columns, factors))
