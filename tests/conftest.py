"""Shared synthetic markets (a few Treasury days, built by hand, no files) and ``impl``."""

import importlib
from collections.abc import Callable
from datetime import date
from types import ModuleType

import numpy as np
import pytest
from bondlab.data.treasury import TreasuryDay

from backtestlab import backtest, market
from backtestlab.formula import parser
from backtestlab.market import MarketHistory, build_history
from backtestlab.universe import UNIVERSE

# The module each shared test file checks. `exercises/conftest.py` maps the same tests to
# the learner's files instead (quant-core's pattern).
ENGINE: dict[str, ModuleType] = {
    "test_market_day": market,
    "test_parser_core": parser,
    "test_backtest": backtest,
    # The package re-exports a function named `bootstrap`, so take the submodule by name.
    "test_bootstrap_core": importlib.import_module("backtestlab.luck.bootstrap"),
    "test_deflated_core": importlib.import_module("backtestlab.luck.deflated"),
}


@pytest.fixture
def impl(request: pytest.FixtureRequest) -> ModuleType:
    """Return the module under test: here the engine's own.

    ``exercises/conftest.py`` replaces this fixture with your version, so the same tests
    check your work.
    """
    name = request.module.__name__.rpartition(".")[2]
    if name not in ENGINE:
        msg = f"{name} asks for `impl`, but only {sorted(ENGINE)} have one"
        raise LookupError(msg)
    return ENGINE[name]


SMALL_DATES = (
    date(2026, 12, 7),
    date(2026, 12, 8),
    date(2026, 12, 9),
    date(2026, 12, 10),
    date(2026, 12, 11),
    date(2026, 12, 14),
)
_BASE = (0.040, 0.041, 0.042, 0.043, 0.0435, 0.044, 0.0445, 0.045)
_SHIFTS = (0.0, 0.0003, -0.0002, 0.0005, 0.0001, -0.0004)


@pytest.fixture(scope="session")
def small_days() -> tuple[TreasuryDay, ...]:
    """Six business days with a gently moving curve; the 7 Yr is not published on day 3."""
    days = []
    for i, (day, shift) in enumerate(zip(SMALL_DATES, _SHIFTS, strict=True)):
        yields = {
            t: base + shift + 0.0001 * i * (n / 7)
            for n, (t, base) in enumerate(zip(UNIVERSE, _BASE, strict=True))
            if not (i == 3 and t.label == "7 Yr")
        }
        days.append(TreasuryDay(day=day, yields=yields))
    return tuple(days)


@pytest.fixture(scope="session")
def small_market(small_days: tuple[TreasuryDay, ...]) -> MarketHistory:
    return build_history(small_days)


_ARRAYS = ("yields", "total", "carry_roll", "rates", "dv01", "funding")


def _assert_same(a: MarketHistory, b: MarketHistory) -> None:
    """Equal days, labels and arrays (``nan`` equal ``nan``, float64 throughout)."""
    assert a.days == b.days
    assert a.method == b.method
    assert a.source == b.source
    for name in _ARRAYS:
        left, right = getattr(a, name), getattr(b, name)
        assert left.dtype == np.float64
        np.testing.assert_array_equal(left, right, err_msg=name)


@pytest.fixture(scope="session")
def assert_same() -> Callable[[MarketHistory, MarketHistory], None]:
    return _assert_same
