r"""Parameter sensitivity: vary each number in the formula and see if the result survives.

A formula such as ``-delta(yield, 20)`` has a number, 20. If the in-sample Sharpe is high
only near 20 and falls away at 17 or 24, the number was fitted to the history. If it varies
smoothly, the result does not hinge on one lucky choice. Each of the first three numbers is
varied alone, over nine values from half to double.

References
----------
.. [1] Bailey, D. H., Borwein, J. M., López de Prado, M., Zhu, Q. J., "Pseudo-Mathematics
   and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample
   Performance", *Notices of the AMS* 61(5), 2014, 458-471.
"""

import math
from dataclasses import dataclass

from backtestlab.backtest import BacktestSettings, SharedFactors, run_shared, shared_factors
from backtestlab.deadline import check_deadline
from backtestlab.formula import FormulaError, numbers, parse, replace_numbers, to_text
from backtestlab.formula.tree import window_ordinals
from backtestlab.market import MarketHistory
from backtestlab.metrics import split_metrics

MAX_NUMBERS = 3
"""Only the first three numbers of a formula are varied (the spec's compute limit)."""

STEPS = 9
"""Values per number: multipliers 2^((k-4)/4) for k = 0..8, half to double."""

MIN_WINDOW = 1
MAX_WINDOW = 2520
ZERO_REASON = "0 can't be varied by a multiple"


@dataclass(frozen=True, slots=True)
class SensitivityLine:
    """One number of the formula and the in-sample Sharpe at each of its nine values.

    ``ordinal`` counts the formula's numbers from 0; ``base`` is its written value;
    ``is_window`` says it is a window length (rounded and clipped to 1..2520 when varied).
    ``values[k]`` is the value tried and ``sharpes[k]`` the annualised in-sample Sharpe
    there (``nan`` where undefined or the variant is not a valid formula); ``values[4]`` is
    ``base`` unchanged. ``reason`` is empty unless the number could not be varied.
    """

    ordinal: int
    base: float
    is_window: bool
    values: tuple[float, ...]
    sharpes: tuple[float, ...]
    reason: str


@dataclass(frozen=True, slots=True)
class Sensitivity:
    """The lines for the first (at most three) numbers of the formula; none if it has none."""

    lines: tuple[SensitivityLine, ...]


def _value(base: float, k: int, *, is_window: bool) -> float:
    """Return ``base * 2**((k-4)/4)``; a window is rounded half up and clipped to 1..2520."""
    x = base * math.pow(2.0, (k - 4) / 4)
    if not is_window:
        return x
    return float(min(max(math.floor(x + 0.5), MIN_WINDOW), MAX_WINDOW))


def sensitivity(
    market: MarketHistory,
    settings: BacktestSettings,
    shared: SharedFactors | None = None,
    *,
    deadline: float | None = None,
) -> Sensitivity:
    r"""Vary each of the first three numbers of the formula, one at a time, over 9 values.

    For number :math:`b` and :math:`k = 0, \dots, 8` the value is
    :math:`b \cdot 2^{(k-4)/4}`, from :math:`b/2` to :math:`2b`, with :math:`k = 4` the
    formula as written. A window length is rounded half up, :math:`\lfloor x + 1/2
    \rfloor`, and clipped to [1, 2520]. Each variant is printed and parsed again, so it
    meets every parser check, then run with the same settings; the in-sample Sharpe is
    kept (a variant the parser rejects gives ``nan``). Only in-sample days enter: a
    smooth plateau across the nine values is robust, a lone spike is a fit.

    The trailing factors (for a ``parallel_slope`` hedge or a factor field) do not depend
    on the formula's numbers, so they are fitted once, or taken from ``shared``
    (:func:`backtestlab.backtest.shared_factors` of the same market and settings), and
    reused by every variant; each Sharpe is bit-identical to ``run`` on that variant.

    ``deadline`` is an optional ``time.monotonic()`` instant, checked before each variant
    and inside its run (:mod:`backtestlab.deadline`); ``None`` checks nothing and changes
    no number.

    Raises
    ------
    RunTimeout
        If ``deadline`` passes before the last variant is run.

    References
    ----------
    .. [1] Bailey, D. H., Borwein, J. M., López de Prado, M., Zhu, Q. J., "Pseudo-Mathematics
       and Financial Charlatanism", *Notices of the AMS* 61(5), 2014, 458-471.
    """
    tree = parse(settings.formula)
    windows = window_ordinals(tree)
    if shared is None:
        shared = shared_factors(market, settings, deadline=deadline)
    lines: list[SensitivityLine] = []
    for number in numbers(tree)[:MAX_NUMBERS]:
        is_window = number.ordinal in windows
        if number.value == 0:
            lines.append(
                SensitivityLine(
                    number.ordinal,
                    number.value,
                    is_window,
                    (0.0,) * STEPS,
                    (math.nan,) * STEPS,
                    ZERO_REASON,
                )
            )
            continue
        values = tuple(_value(number.value, k, is_window=is_window) for k in range(STEPS))
        sharpes: list[float] = []
        for value in values:
            check_deadline(deadline)
            text = to_text(replace_numbers(tree, {number.ordinal: value}))
            try:
                variant = parse(text)
            except FormulaError:
                sharpes.append(math.nan)
                continue
            varied = BacktestSettings(
                formula=to_text(variant),
                tenors=settings.tenors,
                hedge=settings.hedge,
                cost_bp=settings.cost_bp,
                split=settings.split,
                delay=settings.delay,
            )
            varied_run = run_shared(market, varied, shared, deadline=deadline)
            sharpes.append(split_metrics(varied_run).in_sample.sharpe)
        lines.append(
            SensitivityLine(number.ordinal, number.value, is_window, values, tuple(sharpes), "")
        )
    return Sensitivity(tuple(lines))
