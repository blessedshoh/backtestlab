"""Parameter sensitivity on the bundled history.

Expected grids are worked by hand from the rule: multiplier 2**((k - 4) / 4), a window
rounded half up and clipped to 1..2520.
"""

import dataclasses
import math
from datetime import date

import numpy as np
from numpy.typing import NDArray

from backtestlab.backtest import BacktestSettings, run, shared_factors
from backtestlab.luck.sensitivity import sensitivity
from backtestlab.market import MarketHistory
from backtestlab.metrics import split_metrics
from backtestlab.storage import bundled_history

MARKET: MarketHistory = bundled_history()
SPLIT = date(2010, 1, 1)


def _settings(formula: str, split: date = SPLIT) -> BacktestSettings:
    return BacktestSettings(
        formula=formula, tenors=("10 Yr",), hedge="none", cost_bp=0.5, split=split
    )


def test_window_grid_by_hand() -> None:
    # The base 20 times the multipliers 0.5, 0.595, 0.707, 0.841, 1, 1.189, 1.414, 1.682, 2
    # is 10, 11.89, 14.14, 16.82, 20, 23.78, 28.28, 33.64, 40; rounded half up.
    line = sensitivity(MARKET, _settings("-delta(yield, 20)")).lines[0]
    assert line.ordinal == 0
    assert line.base == 20
    assert line.is_window
    assert list(line.values) == [10, 12, 14, 17, 20, 24, 28, 34, 40]
    assert len(line.sharpes) == 9
    assert line.reason == ""


def test_constant_grid_is_exact() -> None:
    line = sensitivity(MARKET, _settings("yield > 5")).lines[0]
    assert not line.is_window
    for k, value in enumerate(line.values):
        assert math.isclose(value, 5 * 2 ** ((k - 4) / 4), rel_tol=1e-12)


def test_middle_point_is_the_run() -> None:
    settings = _settings("-delta(yield, 20)")
    expected = split_metrics(run(MARKET, settings)).in_sample.sharpe
    line = sensitivity(MARKET, settings).lines[0]
    assert line.sharpes[4] == expected


def test_zero_literal_reported() -> None:
    line = sensitivity(MARKET, _settings("yield > 0")).lines[0]
    assert line.base == 0
    assert line.reason == "0 can't be varied by a multiple"
    assert all(math.isnan(s) for s in line.sharpes)


def test_window_clipped_to_limits() -> None:
    low = sensitivity(MARKET, _settings("ts_mean(yield, 1)")).lines[0]
    # 1 * multiplier, rounded half up: 0.5 -> 1, 1.41 -> 1, 1.68 -> 2, 2 -> 2.
    assert list(low.values) == [1, 1, 1, 1, 1, 1, 1, 2, 2]
    assert min(low.values) >= 1
    high = sensitivity(MARKET, _settings("ts_mean(yield, 2000)")).lines[0]
    assert high.values[8] == 2520  # 4000 clipped
    assert high.values[7] == 2520  # 3363 clipped
    assert high.values[4] == 2000
    assert high.values[0] == 1000
    assert all(1 <= v <= 2520 for v in high.values)


def test_no_numbers_no_lines() -> None:
    assert sensitivity(MARKET, _settings("yield")).lines == ()


def test_only_first_three_numbers() -> None:
    result = sensitivity(MARKET, _settings("delta(yield, 5) + 2 * 3 + 4"))
    assert [line.ordinal for line in result.lines] == [0, 1, 2]
    assert [line.base for line in result.lines] == [5, 2, 3]
    assert [line.is_window for line in result.lines] == [True, False, False]


def test_uses_in_sample_only() -> None:
    settings = _settings("-delta(yield, 20)")
    cut = next(i for i, d in enumerate(MARKET.days) if d >= SPLIT)
    rng = np.random.default_rng(1)

    def noisy(a: NDArray[np.float64], low: float, high: float) -> NDArray[np.float64]:
        out = a.copy()
        out[cut:] = rng.uniform(low, high, out[cut:].shape)
        return out

    other = dataclasses.replace(
        MARKET,
        yields=noisy(MARKET.yields, 1.0, 7.0),
        total=noisy(MARKET.total, -0.05, 0.05),
        carry_roll=noisy(MARKET.carry_roll, -0.05, 0.05),
        rates=noisy(MARKET.rates, -0.05, 0.05),
        dv01=noisy(MARKET.dv01, 0.02, 0.1),
        funding=noisy(MARKET.funding, 0.0, 0.001),
    )
    a = sensitivity(MARKET, settings).lines[0].sharpes
    b = sensitivity(other, settings).lines[0].sharpes
    np.testing.assert_array_equal(a, b)


def _recent(start: date, stop: date) -> MarketHistory:
    """Return the bundled history's days in [start, stop), so that plain runs are cheap."""
    keep = [i for i, d in enumerate(MARKET.days) if start <= d < stop]
    rows = slice(keep[0], keep[-1] + 1)
    return MarketHistory(
        days=MARKET.days[rows],
        yields=MARKET.yields[rows],
        total=MARKET.total[rows],
        carry_roll=MARKET.carry_roll[rows],
        rates=MARKET.rates[rows],
        dv01=MARKET.dv01[rows],
        funding=MARKET.funding[rows],
    )


def test_shared_factors_give_the_plain_runs_sharpes() -> None:
    """Fitting the factors once gives bit-identical Sharpes to a plain ``run`` per variant.

    A ``parallel_slope`` hedge and a ``slope`` field both use the trailing PCA; the
    expected value of each point is ``run`` on that variant's own formula text, written
    out here, which fits the factors afresh.
    """
    market = _recent(date(2015, 1, 1), date(2020, 1, 1))
    settings = BacktestSettings(
        formula="ts_zscore(yield, 60) * delta(slope, 20)",
        tenors=("2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr"),
        hedge="parallel_slope",
        cost_bp=0.5,
        split=date(2018, 1, 1),
    )
    shared = shared_factors(market, settings)
    assert shared.factors is not None
    for result in (sensitivity(market, settings), sensitivity(market, settings, shared)):
        assert [line.values for line in result.lines] == [
            (30, 36, 42, 50, 60, 71, 85, 101, 120),
            (10, 12, 14, 17, 20, 24, 28, 34, 40),
        ]
        for line in result.lines:
            for value, sharpe in zip(line.values, line.sharpes, strict=True):
                windows = (int(value), 20) if line.ordinal == 0 else (60, int(value))
                text = f"ts_zscore(yield, {windows[0]}) * delta(slope, {windows[1]})"
                plain = dataclasses.replace(settings, formula=text)
                expected = split_metrics(run(market, plain)).in_sample.sharpe
                assert math.isfinite(expected)
                assert sharpe == expected, (line.ordinal, value)
