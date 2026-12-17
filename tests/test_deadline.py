"""A run's time limit: every stage stops at its deadline, and no deadline changes nothing."""

import time
from datetime import date

import numpy as np
import pytest

from backtestlab import RunTimeout, bundled_history
from backtestlab.backtest import BacktestSettings, run, run_shared, shared_factors
from backtestlab.deadline import check_deadline
from backtestlab.factors import trailing_factors
from backtestlab.formula.evaluate import evaluate
from backtestlab.formula.parser import parse
from backtestlab.luck import Attempts, bootstrap, luck_report, random_shifts, sensitivity
from backtestlab.market import MarketHistory
from backtestlab.service import handle

ALL_TENORS = ["3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr"]
# Six 2520-day ranks on eight maturities with the PCA hedge: about a minute without a limit
# (each rank node takes a few tenths of a second, and sensitivity reruns the formula 27 times).
HEAVY = "+".join(
    f"ts_rank({field},{2520 - k})"
    for k, field in enumerate(("yield", "carry", "rolldown", "slope", "level", "curvature"))
)


@pytest.fixture(scope="module")
def market() -> MarketHistory:
    return bundled_history()


@pytest.fixture
def ticking(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the deadline's clock with one that reads 0, 1, 2, ... (one tick per check)."""
    calls = [0]

    def clock() -> float:
        calls[0] += 1
        return float(calls[0] - 1)

    monkeypatch.setattr("backtestlab.deadline.monotonic", clock)
    return calls


def _settings(formula: str = "-delta(yield, 20)") -> BacktestSettings:
    return BacktestSettings(formula, ("2 Yr", "5 Yr", "10 Yr"), "parallel", 0.5, date(2010, 1, 1))


def test_no_deadline_checks_nothing() -> None:
    check_deadline(None)


def test_a_future_deadline_passes_and_a_past_one_raises() -> None:
    check_deadline(time.monotonic() + 60.0)
    with pytest.raises(RunTimeout, match="time limit"):
        check_deadline(time.monotonic() - 1.0)


def test_a_past_deadline_stops_a_run_at_once(market: MarketHistory) -> None:
    payload = {
        "formula": HEAVY,
        "tenors": ALL_TENORS,
        "hedge": "parallel_slope",
        "costBp": 0.5,
        "delay": 1,
        "split": "2015-01-01",
        "attempts": {"count": 0, "sharpes": []},
    }
    started = time.monotonic()
    with pytest.raises(RunTimeout):
        handle("run", payload, market, deadline=time.monotonic() - 1.0)
    assert time.monotonic() - started < 1.0  # no node was evaluated


def test_a_heavy_run_stops_soon_after_its_deadline(market: MarketHistory) -> None:
    """Without a limit this run takes about a minute; with 1 s it stops within a few."""
    payload = {
        "formula": HEAVY,
        "tenors": ALL_TENORS,
        "hedge": "parallel_slope",
        "costBp": 0.5,
        "delay": 1,
        "split": "2015-01-01",
        "attempts": {"count": 0, "sharpes": []},
    }
    started = time.monotonic()
    with pytest.raises(RunTimeout):
        handle("run", payload, market, deadline=started + 1.0)
    elapsed = time.monotonic() - started
    assert elapsed < 10.0  # the 1 s limit plus one operator and the factor fit, with margin


def test_the_evaluator_checks_before_every_node(market: MarketHistory, ticking: list[int]) -> None:
    """``-delta(yield, 20) + 1`` has 5 nodes; a limit of 3 ticks stops it mid-tree."""
    tree = parse("-delta(yield, 20) + 1")
    with pytest.raises(RunTimeout):
        evaluate(tree, market, (3, 5, 7), deadline=2.5)
    assert ticking[0] == 4  # ticks 0, 1, 2 passed, tick 3 > 2.5 stopped it


def test_bootstrap_checks_between_chunks(ticking: list[int]) -> None:
    """1,000 paths are drawn 100 at a time; a limit of 3 ticks stops it at the fourth chunk."""
    days = tuple(date.fromordinal(date(2020, 1, 1).toordinal() + k) for k in range(300))
    pnl = np.sin(np.arange(300.0))
    with pytest.raises(RunTimeout):
        bootstrap(pnl, days, n_paths=1000, deadline=2.5)
    assert ticking[0] == 4


def test_random_strategies_check_between_shifts(market: MarketHistory, ticking: list[int]) -> None:
    result = run(market, _settings())
    with pytest.raises(RunTimeout):
        random_shifts(result, market, n_shifts=1000, deadline=4.5)
    assert ticking[0] == 6


def test_sensitivity_checks_between_variants(market: MarketHistory, ticking: list[int]) -> None:
    """Each variant checks once before it starts and once per node (5 here) inside its run."""
    settings = _settings()
    shared = shared_factors(market, settings)
    with pytest.raises(RunTimeout):
        sensitivity(market, settings, shared, deadline=20.5)
    assert ticking[0] == 22  # three variants of 7 checks each, and the fourth's first


def test_luck_report_hands_the_deadline_on(market: MarketHistory) -> None:
    with pytest.raises(RunTimeout):
        luck_report(market, _settings(), Attempts(0, ()), deadline=time.monotonic() - 1.0)
    with pytest.raises(RunTimeout):
        run_shared(
            market,
            _settings(),
            shared_factors(market, _settings()),
            deadline=time.monotonic() - 1.0,
        )


def test_a_deadline_passed_during_the_factor_fit_stops_the_fit(market: MarketHistory) -> None:
    """The fit checks the deadline before each monthly refit, so it does not run to its end.

    A deadline already past stops it at the first refit; the full fit of all months, which
    takes far longer than one refit, is the bound it is compared with.
    """
    columns = (3, 5, 7)
    began = time.monotonic()
    trailing_factors(market, columns)
    full = time.monotonic() - began
    began = time.monotonic()
    with pytest.raises(RunTimeout):
        trailing_factors(market, columns, deadline=began - 1.0)
    assert time.monotonic() - began < full / 10
