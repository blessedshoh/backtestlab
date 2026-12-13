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
from backtestlab.luck.shifts import ShiftResult, random_shifts

__all__ = [
    "BootstrapResult",
    "Percentiles",
    "ShiftResult",
    "bootstrap",
    "optimal_block_length",
    "random_shifts",
    "stationary_indices",
]
