"""Random strategies by circular shift, on the bundled history (shifts need years of days).

Expected values come from properties of the method: a constant book ties every shift, offsets
stay in range, perfect foresight beats shifted copies of itself, and costs follow the
shifted positions.
"""

import math
from datetime import date

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from backtestlab.backtest import BacktestResult, BacktestSettings, pnl_parts, run
from backtestlab.luck.shifts import _offsets, _shifted_book, random_shifts
from backtestlab.market import MarketHistory
from backtestlab.metrics import live_start
from backtestlab.storage import bundled_history
from backtestlab.universe import select

MARKET: MarketHistory = bundled_history()
SPLIT = date(2010, 1, 1)
N = 100


def _settings(formula: str, cost_bp: float, split: date = SPLIT) -> BacktestSettings:
    return BacktestSettings(
        formula=formula, tenors=("10 Yr",), hedge="none", cost_bp=cost_bp, split=split
    )


def test_constant_positions_tie_every_shift() -> None:
    result = run(MARKET, _settings("1", 0.0))
    shifts = random_shifts(result, MARKET, n_shifts=N)
    assert shifts.n_shifts == N
    assert shifts.share_in_sample == 0.5
    assert shifts.share_out_of_sample == 0.5
    assert shifts.reason == ""


@given(
    length=st.integers(min_value=2, max_value=9000),
    min_offset=st.integers(min_value=1, max_value=252),
    seed=st.integers(min_value=0, max_value=2**32 - 1),
)
def test_offsets_respect_the_minimum(length: int, min_offset: int, seed: int) -> None:
    if length < 2 * min_offset:
        return
    offsets = _offsets(length, min_offset, 50, seed)
    assert offsets.shape == (50,)
    assert offsets.min() >= min_offset
    assert offsets.max() <= length - min_offset


def test_same_seed_gives_identical_shares() -> None:
    result = run(MARKET, _settings("-delta(yield, 20)", 0.5))
    a = random_shifts(result, MARKET, n_shifts=N, seed=3)
    b = random_shifts(result, MARKET, n_shifts=N, seed=3)
    np.testing.assert_array_equal(a.sharpes_in_sample, b.sharpes_in_sample)
    np.testing.assert_array_equal(a.sharpes_out_of_sample, b.sharpes_out_of_sample)


def test_planted_timing_beats_shifts() -> None:
    # Perfect foresight: held[d] knows the sign of r(d), the return it is held over.
    column = select(("10 Yr",))
    sign = np.sign(np.nan_to_num(MARKET.rates[:, column]))
    held = 10_000.0 * sign
    pnl, carry, rates, funding, costs = pnl_parts(held, MARKET, column, 0.0)
    result = BacktestResult(
        days=MARKET.days,
        positions=held,
        pnl=pnl,
        carry_roll=carry,
        rates=rates,
        funding=funding,
        costs=costs,
        settings=_settings("1", 0.0),
    )
    shifts = random_shifts(result, MARKET, n_shifts=N)
    assert shifts.share_in_sample > 0.99
    assert shifts.share_out_of_sample > 0.99


def test_short_period_is_undefined() -> None:
    split = MARKET.days[-22]  # about a month of out-of-sample days
    result = run(MARKET, _settings("-delta(yield, 20)", 0.0, split))
    shifts = random_shifts(result, MARKET, n_shifts=N)
    assert math.isnan(shifts.share_out_of_sample)
    assert "out-of-sample" in shifts.reason
    assert not math.isnan(shifts.share_in_sample)


def test_period_with_no_live_days_is_undefined() -> None:
    result = run(MARKET, _settings("ts_mean(yield, 2520)", 0.0, date(1995, 1, 1)))
    shifts = random_shifts(result, MARKET, n_shifts=N)
    assert math.isnan(shifts.share_in_sample)
    assert "in-sample" in shifts.reason


def test_costs_follow_shifted_positions() -> None:
    cost_bp = 0.5
    result = run(MARKET, _settings("-delta(yield, 20)", cost_bp))
    start = live_start(result.positions)
    assert start is not None
    length = len(MARKET.days) - 1 - start
    offset = 400
    held, parts = _shifted_book(result, MARKET, start, offset)
    costs = parts[4]
    # The shifted rows are the live segment rolled by `offset`; warm-up rows stay zero.
    segment = result.positions[start : len(MARKET.days) - 1]
    np.testing.assert_array_equal(held[start : start + length], np.roll(segment, offset, axis=0))
    assert not held[:start].any()
    expected = cost_bp * np.abs(np.diff(held, axis=0, prepend=np.zeros((1, 1)))).sum(axis=1)
    np.testing.assert_allclose(costs[:-1], expected[:-1], rtol=1e-12)
    assert math.isnan(costs[-1])
