"""The backtest loop: timing, parts, costs, validation, and the bundled-history run.

The tests that call ``run`` take ``impl``, the module whose ``run`` is checked: the engine's
``backtestlab.backtest`` here, your ``exercises/backtest.py`` in ``exercises/test_backtest.py``.
"""

import dataclasses
import math
from datetime import date
from typing import Literal, Protocol, cast

import numpy as np
import pytest
from bondlab.data.treasury import TreasuryDay

from backtestlab.backtest import BacktestResult, BacktestSettings
from backtestlab.hedge import HedgeMode
from backtestlab.market import MarketHistory, build_history
from backtestlab.metrics import metrics
from backtestlab.storage import bundled_history
from backtestlab.universe import UNIVERSE

# 1 on day 2 only: the 10 Yr yield fell 0.04 on day 2 (4.54 -> 4.50) and is below 4.505.
DAY_TWO = "(delta(yield, 1) < -0.035) * (yield < 4.505)"
SPLIT = date(2010, 1, 1)


def _settings(
    formula: str,
    tenors: tuple[str, ...] = ("10 Yr",),
    *,
    cost_bp: float = 0.0,
    delay: Literal[0, 1] = 1,
    hedge: HedgeMode = "none",
) -> BacktestSettings:
    return BacktestSettings(
        formula=formula, tenors=tenors, hedge=hedge, cost_bp=cost_bp, delay=delay, split=SPLIT
    )


class BacktestImpl(Protocol):
    """What these tests need from ``impl``."""

    def run(self, market: MarketHistory, settings: BacktestSettings) -> BacktestResult: ...


class _Build(Protocol):
    def __call__(self, **fields: object) -> BacktestSettings: ...


def _raw(**changes: object) -> BacktestSettings:
    """Build settings with values the type hints forbid, to reach the runtime checks."""
    build = cast("_Build", BacktestSettings)
    fields: dict[str, object] = {
        "formula": "1",
        "tenors": ("10 Yr",),
        "hedge": "none",
        "cost_bp": 0.0,
        "delay": 1,
        "split": SPLIT,
    }
    return build(**{**fields, **changes})


def _earned(market: MarketHistory, row: int, col: int, book: float) -> float:
    """Hand-worked P/L of ``book`` dollars of DV01 in one tenor over r(row)."""
    notional = book / market.dv01[row, col]
    return float(
        notional * (market.carry_roll[row, col] + market.rates[row, col] - market.funding[row])
    )


def test_delay_one_earns_the_day_after_next(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    result = impl.run(small_market, _settings(DAY_TWO, delay=1))
    expected = np.zeros(6)
    expected[3] = _earned(small_market, 3, 7, 10_000.0)
    np.testing.assert_allclose(result.pnl[:5], expected[:5], atol=1e-9)
    assert math.isnan(result.pnl[5])
    assert expected[3] != 0.0


def test_delay_zero_earns_the_next_day(impl: BacktestImpl, small_market: MarketHistory) -> None:
    result = impl.run(small_market, _settings(DAY_TWO, delay=0))
    expected = np.zeros(5)
    expected[2] = _earned(small_market, 2, 7, 10_000.0)
    np.testing.assert_allclose(result.pnl[:5], expected, atol=1e-9)
    assert expected[2] != 0.0


def test_positions_are_the_shifted_targets(impl: BacktestImpl, small_market: MarketHistory) -> None:
    delayed = impl.run(small_market, _settings(DAY_TWO, delay=1))
    immediate = impl.run(small_market, _settings(DAY_TWO, delay=0))
    assert immediate.positions[2, 0] == pytest.approx(10_000.0)
    assert delayed.positions[3, 0] == pytest.approx(10_000.0)
    assert np.count_nonzero(delayed.positions) == 1


def test_parts_add_to_pnl(impl: BacktestImpl, small_market: MarketHistory) -> None:
    result = impl.run(
        small_market, _settings("rank(carry) - 0.5", ("2 Yr", "5 Yr", "10 Yr"), cost_bp=0.3)
    )
    left = result.carry_roll + result.rates - result.funding - result.costs
    np.testing.assert_allclose(result.pnl[:5], left[:5], atol=1e-9)


def test_costs_only_when_positions_change(impl: BacktestImpl, small_market: MarketHistory) -> None:
    result = impl.run(small_market, _settings("1", cost_bp=0.5, delay=1))
    # held = 0 on day 0, then 10,000 flat: only day 1 pays 0.5 bp x 10,000.
    np.testing.assert_allclose(result.costs[:5], [0.0, 5_000.0, 0.0, 0.0, 0.0], atol=1e-9)
    assert math.isnan(result.costs[5])


def test_costs_on_a_sign_flip_count_both_legs(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    # Flat on day 0 (no 1-day change yet), short 10,000 from day 1, long on day 2 and short
    # again on day 3: changes of 10,000, 20,000 and 20,000 at 1 bp each.
    result = impl.run(small_market, _settings(f"if({DAY_TWO}, 1, -1)", cost_bp=1.0, delay=0))
    np.testing.assert_allclose(result.costs[:5], [0.0, 10_000.0, 20_000.0, 20_000.0, 0.0])


def test_settings_validation_names_the_value() -> None:
    with pytest.raises(ValueError, match=r"cost_bp.*-1"):
        _settings("1", cost_bp=-1.0)
    with pytest.raises(ValueError, match=r"cost_bp.*nan"):
        _settings("1", cost_bp=math.nan)
    with pytest.raises(ValueError, match=r"delay.*2"):
        _raw(delay=2)
    with pytest.raises(ValueError, match=r"delay.*True.*bool"):
        _raw(delay=True)
    with pytest.raises(ValueError, match=r"delay.*1\.0.*float"):
        _raw(delay=1.0)
    with pytest.raises(ValueError, match="tenors"):
        _raw(tenors=())
    with pytest.raises(ValueError, match="4 Yr"):
        _raw(tenors=("4 Yr",))
    with pytest.raises(ValueError, match="formula"):
        _raw(formula="   ")
    with pytest.raises(ValueError, match=r"hedge.*sideways"):
        _raw(hedge="sideways")


@pytest.mark.edge
def test_non_finite_cells_contribute_zero_to_every_part(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    carry_roll = small_market.carry_roll.copy()
    carry_roll[2, 7] = math.nan
    broken = dataclasses.replace(small_market, carry_roll=carry_roll)
    tenors = ("5 Yr", "10 Yr")
    result = impl.run(broken, _settings("1", tenors, delay=0))
    clean = impl.run(small_market, _settings("1", tenors, delay=0))
    # On row 2 only the 5 Yr (held 5,000) contributes, to every part.
    notional = 5_000.0 / small_market.dv01[2, 5]
    assert result.carry_roll[2] == pytest.approx(notional * small_market.carry_roll[2, 5])
    assert result.rates[2] == pytest.approx(notional * small_market.rates[2, 5])
    assert result.funding[2] == pytest.approx(notional * small_market.funding[2])
    # The other rows are untouched.
    for name in ("pnl", "carry_roll", "rates", "funding"):
        a, b = getattr(result, name), getattr(clean, name)
        np.testing.assert_allclose(a[[0, 1, 3, 4]], b[[0, 1, 3, 4]])
    left = result.carry_roll + result.rates - result.funding - result.costs
    np.testing.assert_allclose(result.pnl[:5], left[:5], atol=1e-9)
    assert np.isfinite(result.pnl[:5]).all()


@pytest.mark.edge
def test_missing_funding_day_contributes_zero(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    """A day whose funding is ``nan`` adds 0 to every part.

    The stored history carries the last 3 Mo yield forward (``build_history``), so this
    happens only before the first 3 Mo yield of the history.
    """
    funding = small_market.funding.copy()
    funding[1] = math.nan
    broken = dataclasses.replace(small_market, funding=funding)
    result = impl.run(broken, _settings("1", ("5 Yr", "10 Yr"), delay=0))
    assert result.pnl[1] == 0.0
    assert result.carry_roll[1] == 0.0
    assert result.funding[1] == 0.0
    assert np.isfinite(result.pnl[:5]).all()


@pytest.mark.edge
def test_day_without_a_three_month_yield_keeps_its_pnl(
    impl: BacktestImpl, small_days: tuple[TreasuryDay, ...]
) -> None:
    """Day 2 publishes no 3 Mo yield: the book still earns its bond return that day.

    Its cash leg is day 1's 3 Mo yield over day 2's one-day gap (2026-12-09 -> 12-10).
    """
    three_month = next(t for t in UNIVERSE if t.label == "3 Mo")
    days = tuple(
        TreasuryDay(day=d.day, yields={t: y for t, y in d.yields.items() if t != three_month})
        if i == 2
        else d
        for i, d in enumerate(small_days)
    )
    market = build_history(days)
    result = impl.run(market, _settings("1", delay=0))
    funding = small_days[1].yields[three_month] / 365
    notional = 10_000.0 / market.dv01[2, 7]
    expected = notional * (market.carry_roll[2, 7] + market.rates[2, 7] - funding)
    assert result.pnl[2] == pytest.approx(expected, rel=1e-12)
    assert result.funding[2] == pytest.approx(notional * funding, rel=1e-12)
    assert abs(expected) > 0.0


def test_every_array_is_finite_but_the_last_day(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    result = impl.run(small_market, _settings("yield / (yield - yield)", ("5 Yr", "7 Yr", "10 Yr")))
    assert np.isfinite(result.positions).all()
    for name in ("pnl", "carry_roll", "rates", "funding", "costs"):
        a = getattr(result, name)
        assert np.isfinite(a[:-1]).all(), name
        assert math.isnan(a[-1]), name
    assert result.days == small_market.days


def test_missing_tenor_day_flattens_only_that_tenor(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    # The 7 Yr is unpublished on day 3, so its yield (the raw value) is nan then: flat.
    result = impl.run(small_market, _settings("yield", ("5 Yr", "7 Yr", "10 Yr"), delay=0))
    assert result.positions[3, 1] == 0.0
    assert result.positions[3, 0] != 0.0
    assert result.positions[3, 2] != 0.0


def test_parallel_hedge_on_one_tenor_is_an_error(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    with pytest.raises(ValueError, match=r"parallel.*at least 2"):
        impl.run(small_market, _settings("1", hedge="parallel"))
    with pytest.raises(ValueError, match=r"parallel_slope.*at least 3"):
        impl.run(small_market, _settings("1", ("5 Yr", "10 Yr"), hedge="parallel_slope"))


def test_parallel_hedge_nets_to_zero(impl: BacktestImpl, small_market: MarketHistory) -> None:
    result = impl.run(
        small_market, _settings("rank(carry)", ("2 Yr", "5 Yr", "10 Yr"), hedge="parallel")
    )
    np.testing.assert_allclose(result.positions.sum(axis=1), 0.0, atol=1e-9)


_THREE = ("2 Yr", "5 Yr", "10 Yr")
_HUGE = "1" + "0" * 200  # 1e200, written out: formulas have no exponents


@pytest.mark.parametrize(
    "formula", ["3119002.7", "y10 * 0 + 7535377.6", "ts_sum(maturity * 0 + 4092582.2, 2)"]
)
def test_formula_equal_across_maturities_is_flat_after_a_parallel_hedge(
    impl: BacktestImpl, small_market: MarketHistory, formula: str
) -> None:
    """The same value in every maturity has no view once the level is hedged: no trade."""
    result = impl.run(small_market, _settings(formula, _THREE, hedge="parallel", cost_bp=0.5))
    np.testing.assert_array_equal(result.positions, 0.0)
    np.testing.assert_array_equal(result.pnl[:-1], 0.0)


def test_a_large_level_does_not_hide_the_spread_from_a_parallel_hedge(
    impl: BacktestImpl, small_market: MarketHistory
) -> None:
    """``yield + 1000000000`` hedged ``parallel`` trades like ``yield``.

    The level cancels in the hedge; what is left is the spread across maturities. Adding
    1e9 stores each yield to within half a unit in the last place of 1e9 (``2**-24``,
    about 6e-8), so each demeaned cell is off by at most about 2.4e-7 against spreads
    ``sum |y - mean y|`` of at least 0.2 (percent) across the 2, 5 and 10 Yr here. Sizing
    turns that into at most ``10000 * 2 * 3 * 2.4e-7 / 0.2``, about $0.07 per bp.
    """
    plain = impl.run(small_market, _settings("yield", _THREE, hedge="parallel"))
    level = impl.run(small_market, _settings("yield + 1000000000", _THREE, hedge="parallel"))
    assert np.abs(plain.positions).sum() > 0.0
    np.testing.assert_allclose(level.positions, plain.positions, rtol=0.0, atol=0.1)


@pytest.mark.parametrize("hedge", ["none", "parallel"])
def test_scaling_a_formula_leaves_the_book_unchanged(
    impl: BacktestImpl, small_market: MarketHistory, hedge: HedgeMode
) -> None:
    """``f`` and ``c f`` (``c > 0``) give the same positions: sizing is relative."""
    base = impl.run(small_market, _settings("delta(yield, 1)", _THREE, hedge=hedge, delay=0))
    assert np.abs(base.positions).sum() > 0.0
    for scale in ("0.0000000000001", "10000000000000", "1" + "0" * 300):
        scaled = impl.run(
            small_market,
            _settings(f"delta(yield, 1) * {scale}", _THREE, hedge=hedge, delay=0),
        )
        np.testing.assert_allclose(scaled.positions, base.positions, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("hedge", ["none", "parallel"])
def test_formula_near_the_float_limit_trades_like_the_plain_one(
    impl: BacktestImpl, small_market: MarketHistory, hedge: HedgeMode
) -> None:
    """``yield * 1e307`` is finite (about 4.5e307) but eight of them overflow a plain sum."""
    every = tuple(t.label for t in UNIVERSE)
    plain = impl.run(small_market, _settings("yield", every, hedge=hedge))
    near = impl.run(small_market, _settings("yield * 1" + "0" * 307, every, hedge=hedge))
    assert np.abs(plain.positions).sum() > 0.0
    np.testing.assert_allclose(near.positions, plain.positions, rtol=1e-12, atol=1e-9)


@pytest.mark.parametrize("hedge", ["none", "parallel"])
def test_formula_beyond_float_range_is_flat_not_an_error(
    impl: BacktestImpl, small_market: MarketHistory, hedge: HedgeMode
) -> None:
    """``yield * 1e200 * 1e200`` overflows to infinity: no view on any day, and no error."""
    result = impl.run(small_market, _settings(f"yield * {_HUGE} * {_HUGE}", _THREE, hedge=hedge))
    np.testing.assert_array_equal(result.positions, 0.0)
    assert np.isfinite(result.pnl[:-1]).all()


def test_end_to_end_long_ten_year_earns_carry(impl: BacktestImpl) -> None:
    market = bundled_history()
    result = impl.run(market, _settings("1", ("10 Yr",), delay=1))
    full = metrics(result, None, None)
    carry = dict(full.parts)["carry_roll"]
    assert carry > 0.0
    assert math.isfinite(full.sharpe)
