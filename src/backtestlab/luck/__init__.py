"""Could a backtest's result be luck? Tests on the daily P/L that ``run`` produces.

Each test lives in its own submodule. This package re-exports their public names, so
``backtestlab.luck.bootstrap`` here is the *function*; take the submodule itself with
``importlib.import_module("backtestlab.luck.bootstrap")``.
"""

from backtestlab.luck.bootstrap import (
    BootstrapResult,
    Percentiles,
    bootstrap,
    optimal_block_length,
    stationary_indices,
)
from backtestlab.luck.deflated import (
    Attempts,
    DeflatedSharpe,
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
)
from backtestlab.luck.sensitivity import Sensitivity, SensitivityLine, sensitivity
from backtestlab.luck.shifts import ShiftResult, random_shifts

__all__ = [
    "Attempts",
    "BootstrapResult",
    "DeflatedSharpe",
    "Percentiles",
    "Sensitivity",
    "SensitivityLine",
    "ShiftResult",
    "bootstrap",
    "deflated_sharpe",
    "expected_max_sharpe",
    "optimal_block_length",
    "probabilistic_sharpe",
    "random_shifts",
    "sensitivity",
    "stationary_indices",
]
