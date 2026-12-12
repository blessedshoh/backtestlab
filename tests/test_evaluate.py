"""Formula evaluation: hand-worked values on the six-day market, edge cases and no lookahead."""

import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from backtestlab.factors import trailing_factors
from backtestlab.formula import (
    FIELDS,
    OPERATORS,
    BinOp,
    BinOpName,
    Call,
    Neg,
    Node,
    Number,
    Ref,
    parse,
)
from backtestlab.formula.evaluate import evaluate
from backtestlab.market import MarketHistory

_ALL = tuple(range(8))
_NAN = float("nan")
# The conftest curve in percent: day i, column n is
# 100 * (base_n + shift_i + 0.0001 * i * n / 7); the 7 Yr (column 6) is missing on day 3.
_BASE = (4.0, 4.1, 4.2, 4.3, 4.35, 4.4, 4.45, 4.5)
_SHIFT = (0.0, 0.03, -0.02, 0.05, 0.01, -0.04)


def _y(day: int, col: int) -> float:
    return _BASE[col] + _SHIFT[day] + 0.01 * day * col / 7


def _run(text: str, market: MarketHistory, columns: tuple[int, ...] = _ALL) -> NDArray[np.float64]:
    return evaluate(parse(text), market, columns)


def test_yield_is_the_stored_percent_yield(small_market: MarketHistory) -> None:
    out = _run("yield", small_market)
    assert out.shape == (6, 8)
    assert out[1, 3] == pytest.approx(_y(1, 3))
    assert math.isnan(out[3, 6])


def test_columns_select_and_order(small_market: MarketHistory) -> None:
    out = _run("yield", small_market, (1, 5))
    assert out.shape == (6, 2)
    assert out[2, 0] == pytest.approx(_y(2, 1))
    assert out[2, 1] == pytest.approx(_y(2, 5))


def test_delta_one_is_the_yield_difference(small_market: MarketHistory) -> None:
    out = _run("delta(yield, 1)", small_market)
    assert np.isnan(out[0]).all()
    for day in (1, 2, 4, 5):
        for col in range(8):
            if (day, col) not in ((3, 6), (4, 6)):
                assert out[day, col] == pytest.approx(_y(day, col) - _y(day - 1, col))
    assert math.isnan(out[3, 6])
    assert math.isnan(out[4, 6])
    assert out[3, 5] == pytest.approx(_y(3, 5) - _y(2, 5))


def test_ts_mean_two_days(small_market: MarketHistory) -> None:
    out = _run("ts_mean(yield, 2)", small_market)
    assert np.isnan(out[0]).all()
    assert out[1, 0] == pytest.approx((4.0 + 4.03) / 2)
    assert out[2, 4] == pytest.approx((_y(1, 4) + _y(2, 4)) / 2)
    assert math.isnan(out[3, 6])
    assert math.isnan(out[4, 6])
    assert out[5, 5] == pytest.approx((_y(4, 5) + _y(5, 5)) / 2)


def test_ts_mean_nan_inside_window_is_nan(small_market: MarketHistory) -> None:
    out = _run("ts_mean(yield, 2)", small_market)
    assert math.isnan(out[3, 6])
    assert math.isnan(out[4, 6])


def test_ts_sum_std_zscore_rank_delay_by_hand(small_market: MarketHistory) -> None:
    assert _run("ts_sum(yield, 2)", small_market)[1, 0] == pytest.approx(4.0 + 4.03)
    assert _run("ts_std(yield, 2)", small_market)[1, 0] == pytest.approx(0.03 / math.sqrt(2))
    # two values a, b: (b - mean) / std = sign(b - a) * sqrt(2) / 2
    z = _run("ts_zscore(yield, 2)", small_market)
    assert z[1, 0] == pytest.approx(math.sqrt(2) / 2)
    assert z[2, 0] == pytest.approx(-math.sqrt(2) / 2)
    r = _run("ts_rank(yield, 2)", small_market)
    assert r[1, 0] == 1.0  # today is the larger of the two
    assert r[2, 0] == 0.0  # today is the smaller
    d = _run("delay(yield, 2)", small_market)
    assert np.isnan(d[:2]).all()
    assert d[2, 0] == pytest.approx(4.0)


def test_ts_rank_ties_get_the_average(small_market: MarketHistory) -> None:
    # y3m - y3m is zero on every day, so a window of equal values ranks 0.5.
    out = _run("ts_rank(y3m - y3m, 3)", small_market)
    assert out[2, 0] == 0.5


def test_rank_of_maturity_is_evenly_spaced(small_market: MarketHistory) -> None:
    out = _run("rank(maturity)", small_market)
    expected = [k / 7 for k in range(8)]
    for day in range(6):
        np.testing.assert_allclose(out[day], expected, atol=1e-15)


def test_rank_skips_unpublished_maturity(small_market: MarketHistory) -> None:
    out = _run("rank(yield)", small_market)
    assert math.isnan(out[3, 6])
    finite = [0, 1, 2, 3, 4, 5, 7]
    np.testing.assert_allclose(out[3, finite], [k / 6 for k in range(7)], atol=1e-15)


def test_rank_ties_average_and_single_value_is_half(small_market: MarketHistory) -> None:
    np.testing.assert_allclose(_run("rank(y3m)", small_market, (1, 3, 5))[0], [0.5] * 3)
    assert _run("rank(yield)", small_market, (2,))[0, 0] == 0.5


def test_cross_operators_use_only_selected_columns(small_market: MarketHistory) -> None:
    out = _run("demean(yield)", small_market, (0, 2, 4))
    day0 = [4.0, 4.2, 4.35]
    np.testing.assert_allclose(out[0], np.array(day0) - np.mean(day0))
    np.testing.assert_allclose(_run("rank(yield)", small_market, (0, 2, 4))[0], [0, 0.5, 1])


def test_zscore_by_hand_and_constant_is_zero(small_market: MarketHistory) -> None:
    out = _run("zscore(maturity)", small_market, (0, 1, 2))  # 0.25, 0.5, 1
    mean = (0.25 + 0.5 + 1) / 3
    std = math.sqrt(((0.25 - mean) ** 2 + (0.5 - mean) ** 2 + (1 - mean) ** 2) / 2)
    np.testing.assert_allclose(out[0], [(m - mean) / std for m in (0.25, 0.5, 1)])
    np.testing.assert_array_equal(_run("zscore(y3m)", small_market), np.zeros((6, 8)))


def test_if_selects_by_condition(small_market: MarketHistory) -> None:
    out = _run("if(yield > 4.32, 1, -1)", small_market)
    np.testing.assert_array_equal(out[0], [-1, -1, -1, -1, 1, 1, 1, 1])
    assert math.isnan(out[3, 6])
    assert np.isnan(_run("if(yield > 5, 1, -1)", small_market)[3, 6])
    assert (_run("if(yield > 5, 1, -1)", small_market)[0] == -1).all()


def test_comparisons_give_one_and_zero(small_market: MarketHistory) -> None:
    assert (_run("yield >= yield", small_market)[0] == 1.0).all()
    assert (_run("yield != yield", small_market)[0] == 0.0).all()
    assert math.isnan(_run("yield == yield", small_market)[3, 6])


def test_elementwise_operators(small_market: MarketHistory) -> None:
    out = _run("abs(-maturity)", small_market)
    np.testing.assert_array_equal(out[0], [0.25, 0.5, 1, 2, 3, 5, 7, 10])
    np.testing.assert_array_equal(_run("sign(-maturity)", small_market)[0], [-1.0] * 8)
    np.testing.assert_allclose(_run("log(maturity)", small_market)[0, 2:4], [0.0, math.log(2)])
    assert _run("min(maturity, 1)", small_market)[0, 3] == 1.0
    assert _run("max(maturity, 1)", small_market)[0, 3] == 2.0


def test_log_of_non_positive_is_nan(small_market: MarketHistory) -> None:
    assert np.isnan(_run("log(maturity - 1)", small_market)[0, :3]).all()


def test_fields_carry_maturity_and_broadcasts(small_market: MarketHistory) -> None:
    np.testing.assert_allclose(
        _run("carry", small_market)[0], [_y(0, c) - _y(0, 0) for c in range(8)], atol=1e-12
    )
    np.testing.assert_array_equal(_run("maturity", small_market)[2], [0.25, 0.5, 1, 2, 3, 5, 7, 10])
    for name, col in (("y3m", 0), ("y2", 3), ("y5", 5), ("y10", 7)):
        out = _run(name, small_market, (1, 4))
        np.testing.assert_allclose(out[1], [_y(1, col)] * 2)


def test_broadcast_fields_do_not_need_the_column_selected(small_market: MarketHistory) -> None:
    assert _run("y10", small_market, (0,))[0, 0] == pytest.approx(4.5)


def test_returns_is_percent_of_total_shifted_one_row(small_market: MarketHistory) -> None:
    out = _run("returns", small_market)
    assert np.isnan(out[0]).all()
    for day in range(1, 6):
        np.testing.assert_allclose(out[day], 100.0 * small_market.total[day - 1])


def test_rolldown_is_interpolated_by_hand(small_market: MarketHistory) -> None:
    out = _run("rolldown", small_market)
    assert math.isnan(out[0, 0])  # 3 Mo: m - 1/12 = 1/6 is below the shortest maturity
    # day 0: linear between neighbours, so rolldown = slope * 1/12 (slope per year)
    assert out[0, 1] == pytest.approx(0.1 / 0.25 / 12)  # 0.25 -> 0.5 : 4.0 -> 4.1
    assert out[0, 2] == pytest.approx(0.1 / 0.5 / 12)  # 0.5 -> 1 : 4.1 -> 4.2
    assert out[0, 3] == pytest.approx(0.1 / 1 / 12)  # 1 -> 2 : 4.2 -> 4.3


def test_rolldown_interpolates_over_the_published_tenors(small_market: MarketHistory) -> None:
    # day 3: the 7 Yr is missing, so the 10 Yr at 10 - 1/12 interpolates between 5 and 10
    out = _run("rolldown", small_market)
    slope = (_y(3, 7) - _y(3, 5)) / 5
    assert out[3, 7] == pytest.approx(slope / 12)
    assert math.isnan(out[3, 6])


def test_rolldown_ignores_the_selection(small_market: MarketHistory) -> None:
    full = _run("rolldown", small_market)
    sub = _run("rolldown", small_market, (3,))
    np.testing.assert_array_equal(sub[:, 0], full[:, 3])


def test_division_by_zero_is_nan_not_inf(small_market: MarketHistory) -> None:
    for text in ("yield / (y2 - y2)", "1 / 0", "log(0)", "yield / (maturity - maturity)"):
        out = _run(text, small_market)
        assert np.isnan(out).all(), text
    out = _run("yield / (yield - yield) * 0", small_market)
    assert not np.isinf(out).any()


def test_overflow_is_nan(small_market: MarketHistory) -> None:
    text = "yield" + " * 10000000000" * 32  # 1e320 times a yield overflows float64
    assert np.isnan(_run(text, small_market)).all()


def test_long_window_is_nan_early_then_finite(small_market: MarketHistory) -> None:
    out = _run("ts_mean(yield, 4)", small_market)
    assert np.isnan(out[:3]).all()
    assert out[3, 0] == pytest.approx(4.0 + 100 * (0.0 + 0.0003 - 0.0002 + 0.0005) / 4)
    assert np.isfinite(out[3, [0, 1, 2, 3, 4, 5, 7]]).all()
    assert math.isnan(out[3, 6])
    assert np.isfinite(out[5, [0, 1, 2, 3, 4, 5, 7]]).all()


def test_window_longer_than_history_is_all_nan_not_an_error(small_market: MarketHistory) -> None:
    for text in ("ts_mean(yield, 2520)", "delta(yield, 7)", "ts_rank(yield, 100)"):
        assert np.isnan(_run(text, small_market)).all(), text


def test_window_of_one(small_market: MarketHistory) -> None:
    np.testing.assert_allclose(
        _run("ts_mean(yield, 1)", small_market)[0], _run("yield", small_market)[0]
    )
    assert np.isnan(_run("ts_std(yield, 1)", small_market)).all()
    assert (_run("ts_rank(yield, 1)", small_market)[0] == 0.5).all()


def test_constant_window_zscore_is_nan(small_market: MarketHistory) -> None:
    assert np.isnan(_run("ts_zscore(maturity, 3)", small_market)).all()


def test_factor_fields_are_nan_before_the_first_fit(small_market: MarketHistory) -> None:
    for name in ("level", "slope", "curvature"):
        assert np.isnan(_run(name, small_market)).all()


def _random_market(rng: np.random.Generator, days: int, missing: float) -> MarketHistory:
    yields = 4.0 + np.cumsum(rng.normal(0.0, 0.05, (days, 8)), axis=0)
    yields[rng.random((days, 8)) < missing] = np.nan
    total = rng.normal(0.0, 0.002, (days, 8))
    total[-1] = np.nan
    empty = np.full((days, 8), np.nan)
    return MarketHistory(
        days=tuple(date(2026, 1, 1) + timedelta(days=i) for i in range(days)),
        yields=yields,
        total=total,
        carry_roll=empty,
        rates=empty.copy(),
        dv01=empty.copy(),
        funding=np.full(days, np.nan),
    )


def test_factor_fields_broadcast_trailing_scores() -> None:
    market = _random_market(np.random.default_rng(7), 300, 0.0)
    columns = (0, 2, 4, 7)
    scores = trailing_factors(market, columns).scores
    assert np.isfinite(scores[-1]).all()
    for k, name in enumerate(("level", "slope", "curvature")):
        out = evaluate(parse(name), market, columns)
        for j in range(len(columns)):
            np.testing.assert_array_equal(out[:, j], scores[:, k])


@pytest.mark.parametrize("columns", [(), (3, 1), (0, 0), (8,), (-1, 2)])
def test_bad_columns_raise_naming_them(
    small_market: MarketHistory, columns: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="columns"):
        evaluate(parse("yield"), small_market, columns)


_BINOPS: tuple[BinOpName, ...] = ("+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=")
_LEAVES = st.one_of(
    st.floats(min_value=0, max_value=10, allow_nan=False).map(lambda v: Number(v, 0, 0)),
    st.sampled_from([f.name for f in FIELDS]).map(lambda n: Ref(n, 0)),
)
_WINDOWS = st.integers(min_value=1, max_value=40).map(lambda w: Number(float(w), 0, 0))


def _extend(children: st.SearchStrategy[Node]) -> st.SearchStrategy[Node]:
    calls = st.sampled_from(OPERATORS).flatmap(
        lambda op: st.tuples(*[children if a == "series" else _WINDOWS for a in op.args]).map(
            lambda args: Call(op.name, args, 0)
        )
    )
    return st.one_of(
        calls,
        children.map(lambda x: Neg(x, 0)),
        st.tuples(st.sampled_from(_BINOPS), children, children).map(
            lambda t: BinOp(t[0], t[1], t[2], 0)
        ),
    )


_TREES = st.recursive(_LEAVES, _extend, max_leaves=6)
_DAYS = 300


@settings(max_examples=40, deadline=None)
@given(
    tree=_TREES,
    t=st.integers(min_value=0, max_value=_DAYS - 2),
    seed=st.integers(min_value=0, max_value=10_000),
    missing=st.sampled_from([0.0, 0.03]),
    columns=st.sampled_from([(0, 2, 3, 5, 7), _ALL, (3,), (1, 6)]),
)
def test_no_lookahead_property(
    tree: Node, t: int, seed: int, missing: float, columns: tuple[int, ...]
) -> None:
    """Rows up to t do not change when total[t:] and yields[t+1:] are replaced by noise.

    total[t] is r(t), known only at t+1, so it is perturbed together with the later rows.
    """
    rng = np.random.default_rng(seed)
    market = _random_market(rng, _DAYS, missing)
    yields = market.yields.copy()
    total = market.total.copy()
    yields[t + 1 :] = rng.uniform(1.0, 7.0, yields[t + 1 :].shape)
    total[t:] = rng.normal(0.0, 0.05, total[t:].shape)
    other = MarketHistory(
        days=market.days,
        yields=yields,
        total=total,
        carry_roll=market.carry_roll,
        rates=market.rates,
        dv01=market.dv01,
        funding=market.funding,
    )
    before = evaluate(tree, market, columns)
    after = evaluate(tree, other, columns)
    assert not np.isinf(before).any()
    np.testing.assert_array_equal(before[: t + 1], after[: t + 1])
