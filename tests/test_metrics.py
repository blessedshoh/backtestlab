"""Metrics on hand-made results: every expected number is worked by hand."""

import math
from datetime import date, timedelta

import numpy as np
import pytest

from backtestlab.backtest import BacktestResult, BacktestSettings
from backtestlab.metrics import live_start, metrics, pnl_stats, split_metrics

SETTINGS = BacktestSettings(
    formula="1",
    tenors=("5 Yr", "10 Yr"),
    hedge="none",
    cost_bp=0.0,
    delay=1,
    split=date(2021, 1, 1),
)


def _result(
    pnl: list[float],
    *,
    start: date = date(2020, 12, 28),
    held: list[list[float]] | None = None,
    parts: tuple[list[float], list[float], list[float], list[float]] | None = None,
    settings: BacktestSettings = SETTINGS,
) -> BacktestResult:
    n = len(pnl)
    days = tuple(start + timedelta(days=i) for i in range(n))
    zeros = [0.0] * (n - 1) + [math.nan]
    carry, rates, funding, costs = parts or (zeros, zeros, zeros, zeros)
    positions = np.array(held if held is not None else [[1.0, 0.0]] * n)
    return BacktestResult(
        days=days,
        positions=positions,
        pnl=np.array(pnl),
        carry_roll=np.array(carry),
        rates=np.array(rates),
        funding=np.array(funding),
        costs=np.array(costs),
        settings=settings,
    )


def test_sharpe_of_known_series() -> None:
    # [1, -1, 1, -1] + 0.1: mean 0.1, deviations +-1, sum of squares 4, sd = sqrt(4/3).
    result = _result([1.1, -0.9, 1.1, -0.9, math.nan])
    m = metrics(result, None, None)
    sd = math.sqrt(4.0 / 3.0)
    assert m.annual_pnl == pytest.approx(0.1 * 252)
    assert m.annual_vol == pytest.approx(sd * math.sqrt(252))
    assert m.sharpe == pytest.approx(0.1 / sd * math.sqrt(252))


def test_sharpe_is_nan_for_flat_or_single_day() -> None:
    assert math.isnan(metrics(_result([1.0, 1.0, 1.0, math.nan]), None, None).sharpe)
    one = metrics(_result([1.0, math.nan]), None, None)
    assert math.isnan(one.sharpe)
    assert math.isnan(one.annual_vol)
    assert one.annual_pnl == pytest.approx(252.0)


def test_drawdown_of_known_series() -> None:
    # cumulative with a leading 0: 0, 2, 1, -2, 2, 1. Peak 2 (index 1), trough -2 (index 3).
    m = metrics(_result([2.0, -1.0, -3.0, 4.0, -1.0, math.nan]), None, None)
    assert m.max_drawdown == pytest.approx(4.0)
    assert m.max_drawdown_days == 2


def test_drawdown_from_the_start_counts_the_opening_zero() -> None:
    m = metrics(_result([-1.0, -2.0, 3.0, math.nan]), None, None)
    assert m.max_drawdown == pytest.approx(3.0)
    assert m.max_drawdown_days == 2


def test_no_drawdown_on_a_rising_series() -> None:
    m = metrics(_result([1.0, 2.0, 3.0, math.nan]), None, None)
    assert m.max_drawdown == 0.0
    assert m.max_drawdown_days == 0


def test_window_is_start_inclusive_end_exclusive() -> None:
    result = _result([1.0, 2.0, 4.0, 8.0, math.nan], start=date(2020, 1, 1))
    m = metrics(result, date(2020, 1, 2), date(2020, 1, 4))  # rows 1 and 2
    assert m.annual_pnl == pytest.approx(3.0 * 252)
    assert m.pnl_by_year == ((2020, 6.0),)
    assert metrics(result, None, date(2020, 1, 2)).pnl_by_year == ((2020, 1.0),)
    assert metrics(result, date(2020, 1, 4), None).pnl_by_year == ((2020, 8.0),)


def test_split_boundaries_and_years() -> None:
    # Days: Dec 28, 29, 30, 31 of 2020, then Jan 1, 2 of 2021 (last is nan).
    result = _result([1.0, 2.0, 3.0, 4.0, 5.0, math.nan])
    s = split_metrics(result)
    assert s.in_sample.pnl_by_year == ((2020, 10.0),)
    assert s.out_of_sample.pnl_by_year == ((2021, 5.0),)
    assert s.full.pnl_by_year == ((2020, 10.0), (2021, 5.0))
    assert s.in_sample.annual_pnl == pytest.approx(2.5 * 252)
    assert s.out_of_sample.annual_pnl == pytest.approx(5.0 * 252)


def test_turnover_and_average_exposure_on_a_hand_made_book() -> None:
    held = [[0.0, 0.0], [1000.0, 0.0], [1000.0, -500.0], [-1000.0, -500.0], [9.0, 9.0]]
    m = metrics(_result([0.0, 0.0, 0.0, 0.0, math.nan], held=held), None, None)
    # Row 0 is warm-up (nothing held), so the window is rows 1-3 (row 3 is the last finite
    # P/L). Sum |change|: 1000, 500, 2000 over 3 days; x 252 / 10,000.
    assert m.turnover == pytest.approx(3500.0 / 3 * 252 / 10_000)
    assert m.avg_abs_dv01 == pytest.approx((1000.0, 1000.0 / 3))


def test_parts_are_totals_in_order() -> None:
    nan = math.nan
    parts = ([1.0, 2.0, nan], [0.5, 0.5, nan], [0.1, 0.1, nan], [0.0, 0.2, nan])
    m = metrics(_result([1.4, 2.2, nan], parts=parts), None, None)
    assert [name for name, _ in m.parts] == ["carry_roll", "rates", "funding", "costs"]
    np.testing.assert_allclose([v for _, v in m.parts], [3.0, 1.0, 0.2, 0.2])


def test_empty_window_is_nan_not_an_error() -> None:
    m = metrics(_result([1.0, 2.0, math.nan]), date(2030, 1, 1), None)
    assert math.isnan(m.annual_pnl)
    assert math.isnan(m.sharpe)
    assert m.pnl_by_year == ()
    assert m.max_drawdown == 0.0


def test_drawdown_days_start_at_the_last_day_of_a_plateau() -> None:
    # cumulative 0, 1, 1, 1, -1: the high 1 is last held at index 3, the trough is index 4.
    m = metrics(_result([1.0, 0.0, 0.0, -2.0, math.nan]), None, None)
    assert m.max_drawdown == pytest.approx(2.0)
    assert m.max_drawdown_days == 1


def test_drawdown_after_a_flat_warm_up_lasts_one_day() -> None:
    m = metrics(_result([0.0, 0.0, 0.0, 0.0, -1.0, math.nan]), None, None)
    assert m.max_drawdown == pytest.approx(1.0)
    assert m.max_drawdown_days == 1


def test_live_start_skips_warm_up() -> None:
    held = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 5.0], [1.0, 0.0]])
    assert live_start(held) == 3
    assert live_start(np.zeros((4, 2))) is None


def _warm_up_book(pnl: list[float]) -> BacktestResult:
    held = [[0.0, 0.0]] * 3 + [[1.0, 0.0]] * (len(pnl) - 3)
    return _result(pnl, held=held)


def test_metrics_ignore_warm_up() -> None:
    m = metrics(_warm_up_book([0.0, 0.0, 0.0, 1.0, -1.0, 2.0, math.nan]), None, None)
    live = np.array([1.0, -1.0, 2.0])
    expected = math.sqrt(252) * live.mean() / live.std(ddof=1)
    assert m.sharpe == pytest.approx(expected)
    assert m.annual_pnl == pytest.approx(live.mean() * 252)


def test_flat_days_after_going_live_count() -> None:
    held = [[0.0, 0.0]] * 3 + [[1.0, 0.0], [0.0, 0.0], [1.0, 0.0], [9.0, 9.0]]
    result = _result([0.0, 0.0, 0.0, 1.0, 0.0, 2.0, math.nan], held=held)
    live = np.array([1.0, 0.0, 2.0])
    expected = math.sqrt(252) * live.mean() / live.std(ddof=1)
    assert metrics(result, None, None).sharpe == pytest.approx(expected)


def test_pnl_stats_constant_series_has_no_sharpe() -> None:
    stats = pnl_stats(np.array([1.0, 1.0, 1.0]))
    assert math.isnan(stats.sharpe)
    assert stats.annual_pnl == pytest.approx(252.0)
    assert stats.max_drawdown == 0.0


def test_pnl_stats_constant_inexact_series_has_no_sharpe() -> None:
    # 0.1 is not exact in binary: the computed standard deviation is a rounding residue
    # (about 1e-17, e.g. for 3 or 12 days), not zero, and must not become a Sharpe of 1e17.
    for n in (3, 12, 30):
        assert np.full(n, 0.1).std(ddof=1) > 0.0  # the residue this test is about
    stats = pnl_stats(np.full(3, 0.1))
    assert math.isnan(stats.sharpe)
    assert stats.annual_pnl == pytest.approx(25.2)
    assert stats.max_drawdown == 0.0


def test_never_live_metrics_are_undefined() -> None:
    held = [[0.0, 0.0]] * 4
    m = metrics(_result([1.0, 2.0, 3.0, math.nan], held=held), None, None)
    assert math.isnan(m.sharpe)
    assert math.isnan(m.annual_pnl)
