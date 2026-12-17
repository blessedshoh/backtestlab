"""The public API: a backtest runs from ``backtestlab`` alone, and P/L from held positions."""

import importlib
from datetime import date

import numpy as np
import pytest

import backtestlab
from backtestlab import backtest as engine
from backtestlab import formula
from backtestlab.market import MarketHistory
from backtestlab.universe import select

NAMES = (
    "bundled_history",
    "load_history",
    "MarketHistory",
    "parse",
    "FormulaError",
    "in_words",
    "HedgeMode",
    "UNIVERSE",
    "select",
    "BacktestSettings",
    "BacktestResult",
    "run",
    "pnl_parts",
    "metrics",
    "split_metrics",
    "Metrics",
    "SplitMetrics",
    "luck_report",
    "LuckReport",
    "Attempts",
    "EXAMPLES",
    "TUTORIAL",
    "Example",
    "TutorialStep",
    "RunTimeout",
)


@pytest.mark.parametrize("name", NAMES)
def test_top_level_exports(name: str) -> None:
    assert name in backtestlab.__all__
    assert getattr(backtestlab, name) is not None


def test_in_words_is_exported_by_the_formula_package() -> None:
    assert "in_words" in formula.__all__
    assert formula.in_words(formula.parse("-yield")) == "minus the yield"


def test_the_book_is_defined_once() -> None:
    metrics_module = importlib.import_module("backtestlab.metrics")
    assert vars(metrics_module)["BOOK_DV01"] is engine.BOOK_DV01


def test_pnl_parts_of_run_positions_are_run_parts(small_market: MarketHistory) -> None:
    """Re-pricing a run's own positions gives its P/L back without re-evaluating."""
    tenors = ("2 Yr", "5 Yr", "10 Yr")
    settings = engine.BacktestSettings(
        formula="rank(carry) - 0.5",
        tenors=tenors,
        hedge="none",
        cost_bp=0.3,
        split=date(2026, 12, 10),
    )
    result = engine.run(small_market, settings)
    parts = engine.pnl_parts(result.positions, small_market, select(tenors), 0.3)
    for got, name in zip(parts, ("pnl", "carry_roll", "rates", "funding", "costs"), strict=True):
        np.testing.assert_array_equal(got, getattr(result, name), err_msg=name)


def test_pnl_parts_hand_worked(small_market: MarketHistory) -> None:
    """$10,000 per bp of the 10 Yr held over r(2) only, bought on day 2 at 0.5 bp."""
    held = np.zeros((6, 1))
    held[2, 0] = 10_000.0
    pnl, carry, rates, funding, costs = engine.pnl_parts(held, small_market, (7,), 0.5)
    notional = 10_000.0 / small_market.dv01[2, 7]
    assert carry[2] == pytest.approx(notional * small_market.carry_roll[2, 7], rel=1e-14)
    assert rates[2] == pytest.approx(notional * small_market.rates[2, 7], rel=1e-14)
    assert funding[2] == pytest.approx(notional * small_market.funding[2], rel=1e-14)
    np.testing.assert_array_equal(costs[:5], [0.0, 0.0, 5_000.0, 5_000.0, 0.0])
    assert pnl[2] == pytest.approx(carry[2] + rates[2] - funding[2] - costs[2], rel=1e-14)
    assert np.isnan(pnl[-1])


def test_pnl_parts_rejects_a_mismatched_book(small_market: MarketHistory) -> None:
    with pytest.raises(ValueError, match=r"\(6, 2\).*\(6, 1\)"):
        engine.pnl_parts(np.zeros((6, 2)), small_market, (7,), 0.0)


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        ((-1,), r"column -1 is outside .* 0 to 7.*\(-1,\)"),
        ((3, 8), r"column 8 is outside .* 0 to 7.*\(3, 8\)"),
        ((7, 3), r"strictly increasing.*\(7, 3\)"),
        ((3, 3), r"strictly increasing.*\(3, 3\)"),
        ((3.0,), r"integers.*3\.0 \(float\)"),
        ((True,), r"integers.*True \(bool\)"),
        ((), r"at least one column.*\(\)"),
    ],
)
def test_pnl_parts_rejects_bad_columns(
    small_market: MarketHistory, columns: tuple[int, ...], match: str
) -> None:
    """Columns are universe column numbers as ``select`` gives them; nothing else is read."""
    with pytest.raises(ValueError, match=match):
        engine.pnl_parts(np.zeros((6, len(columns))), small_market, columns, 0.0)


def test_run_timeout_is_not_a_payload_error() -> None:
    """A run that took too long is not a bad request: no ``ValueError`` handler catches it."""
    assert issubclass(backtestlab.RunTimeout, Exception)
    assert not issubclass(backtestlab.RunTimeout, ValueError)


def test_delay_defaults_to_one() -> None:
    settings = engine.BacktestSettings(
        formula="1", tenors=("10 Yr",), hedge="none", cost_bp=0.0, split=date(2010, 1, 1)
    )
    assert settings.delay == 1
