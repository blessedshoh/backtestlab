"""``run_shared``: the trailing factors fitted once give exactly ``run``'s result."""

import dataclasses
from datetime import date

import numpy as np
import pytest

from backtestlab.backtest import (
    BacktestResult,
    BacktestSettings,
    run,
    run_shared,
    shared_factors,
)
from backtestlab.hedge import HedgeMode
from backtestlab.market import MarketHistory
from backtestlab.storage import bundled_history

MARKET: MarketHistory = bundled_history()
FIVE = ("2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr")
PARTS = ("positions", "pnl", "carry_roll", "rates", "funding", "costs")


def _settings(
    formula: str, hedge: HedgeMode = "parallel_slope", tenors: tuple[str, ...] = FIVE
) -> BacktestSettings:
    return BacktestSettings(
        formula=formula, tenors=tenors, hedge=hedge, cost_bp=0.5, split=date(2010, 1, 1)
    )


def _assert_identical(a: BacktestResult, b: BacktestResult) -> None:
    assert a.days == b.days
    for name in PARTS:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


@pytest.mark.parametrize(
    "settings",
    [
        _settings("ts_zscore(yield, 60) * delta(slope, 20)"),  # factors in formula and hedge
        _settings("-delta(yield, 20)"),  # factors in the hedge only
        _settings("delta(curvature, 5)", hedge="parallel"),  # factors in the formula only
        _settings("-delta(yield, 20)", hedge="parallel"),  # no factors
    ],
)
def test_run_shared_is_run(settings: BacktestSettings) -> None:
    shared = shared_factors(MARKET, settings)
    _assert_identical(run_shared(MARKET, settings, shared), run(MARKET, settings))


def test_factors_fitted_only_when_needed() -> None:
    assert shared_factors(MARKET, _settings("-delta(yield, 20)", hedge="parallel")).factors is None
    assert shared_factors(MARKET, _settings("-delta(yield, 20)")).factors is not None
    assert shared_factors(MARKET, _settings("slope", hedge="none")).factors is not None


def test_missing_factors_are_fitted_when_needed() -> None:
    """Factors made for settings that need none still give ``run`` for ones that do."""
    shared = shared_factors(MARKET, _settings("-delta(yield, 20)", hedge="parallel"))
    settings = _settings("-delta(yield, 20)")
    _assert_identical(run_shared(MARKET, settings, shared), run(MARKET, settings))


def test_factors_of_another_market_are_rejected() -> None:
    settings = _settings("-delta(yield, 20)")
    copy = dataclasses.replace(MARKET)
    with pytest.raises(ValueError, match="another market"):
        run_shared(copy, settings, shared_factors(MARKET, settings))


def test_factors_of_other_maturities_are_rejected() -> None:
    shared = shared_factors(MARKET, _settings("-delta(yield, 20)"))
    other = _settings("-delta(yield, 20)", tenors=("1 Yr", "2 Yr", "5 Yr", "7 Yr", "10 Yr"))
    with pytest.raises(ValueError, match=r"columns \(3, 4, 5, 6, 7\).*columns \(2, 3, 5, 6, 7\)"):
        run_shared(MARKET, other, shared)
