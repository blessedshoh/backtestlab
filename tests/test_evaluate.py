"""Formula evaluation: hand-worked values on the six-day market, edge cases and no lookahead."""

import math
import time
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, given, settings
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
    to_text,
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


def test_returns_is_the_excess_return_in_percent_shifted_one_row(
    small_market: MarketHistory,
) -> None:
    """``returns`` on day t is r(t-1) over cash: 100 (total - funding) of the row before."""
    out = _run("returns", small_market)
    assert np.isnan(out[0]).all()
    for day in range(1, 6):
        excess = small_market.total[day - 1] - small_market.funding[day - 1]
        np.testing.assert_allclose(out[day], 100.0 * excess, rtol=1e-15)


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
    funding = rng.uniform(0.0, 0.0003, days)
    funding[-1] = np.nan
    empty = np.full((days, 8), np.nan)
    return MarketHistory(
        days=tuple(date(2026, 1, 1) + timedelta(days=i) for i in range(days)),
        yields=yields,
        total=total,
        carry_roll=empty,
        rates=empty.copy(),
        dv01=empty.copy(),
        funding=funding,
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


def _perturbed(market: MarketHistory, t: int, rng: np.random.Generator) -> MarketHistory:
    """Return ``market`` with total[t:], funding[t:] and yields[t+1:] replaced by noise.

    total[t] is r(t), known only at t+1, so it goes with the later rows; ``returns`` on
    day t+1 nets it of funding[t], so that goes too.
    """
    yields = market.yields.copy()
    total = market.total.copy()
    funding = market.funding.copy()
    yields[t + 1 :] = rng.uniform(1.0, 7.0, yields[t + 1 :].shape)
    total[t:] = rng.normal(0.0, 0.05, total[t:].shape)
    funding[t:] = rng.uniform(0.0, 0.001, funding[t:].shape)
    return MarketHistory(
        days=market.days,
        yields=yields,
        total=total,
        carry_roll=market.carry_roll,
        rates=market.rates,
        dv01=market.dv01,
        funding=funding,
    )


# 330 consecutive days from 2026-01-01: the factors are first fitted on day 273 (1 Oct), so
# at day 320 there are 48 finite factor days, enough for a 40-day window.
_LOOKAHEAD_DAYS = 330
_LOOKAHEAD_T = 320
_WINDOW_SIZES = (1, 5, 40)


def _lookahead_cases() -> list[Node]:
    """Every field alone, every time operator over every field and window, every cross operator."""
    cases: list[Node] = [Ref(f.name, 0) for f in FIELDS]
    for op in OPERATORS:
        for f in FIELDS:
            if op.kind == "time":
                cases.extend(
                    Call(op.name, (Ref(f.name, 0), Number(float(w), 0, 0)), 0)
                    for w in _WINDOW_SIZES
                )
            elif op.kind == "cross":
                cases.append(Call(op.name, (Ref(f.name, 0),), 0))
    return cases


def _may_be_flat(node: Node) -> bool:
    """Say whether a case is nan in every cell by definition, so it cannot show anything."""
    if not isinstance(node, Call):
        return False
    window = node.args[1] if len(node.args) > 1 else None
    one_day = isinstance(window, Number) and window.value == 1.0
    constant = isinstance(node.args[0], Ref) and node.args[0].name == "maturity"
    return (node.name in {"ts_std", "ts_zscore"} and one_day) or (
        node.name == "ts_zscore" and constant
    )


@pytest.fixture(scope="module")
def lookahead_markets() -> tuple[MarketHistory, MarketHistory]:
    market = _random_market(np.random.default_rng(11), _LOOKAHEAD_DAYS, 0.0)
    return market, _perturbed(market, _LOOKAHEAD_T, np.random.default_rng(12))


@pytest.mark.parametrize("node", _lookahead_cases(), ids=to_text)
def test_no_lookahead_for_every_field_and_operator(
    node: Node, lookahead_markets: tuple[MarketHistory, MarketHistory]
) -> None:
    market, other = lookahead_markets
    before = evaluate(node, market, _ALL)[: _LOOKAHEAD_T + 1]
    after = evaluate(node, other, _ALL)[: _LOOKAHEAD_T + 1]
    np.testing.assert_array_equal(before, after)
    if not _may_be_flat(node):
        assert np.isfinite(before).any(), "the case is all nan, so it proves nothing"


_BINOPS: tuple[BinOpName, ...] = ("+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=")
_REFS = st.sampled_from([f.name for f in FIELDS]).map(lambda n: Ref(n, 0))
_LEAVES = st.one_of(
    _REFS,
    _REFS,
    _REFS,
    st.floats(min_value=0, max_value=10, allow_nan=False).map(lambda v: Number(v, 0, 0)),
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
        calls,
        calls,
        children.map(lambda x: Neg(x, 0)),
        st.tuples(st.sampled_from(_BINOPS), children, children).map(
            lambda t: BinOp(t[0], t[1], t[2], 0)
        ),
    )


_TREES = st.recursive(_LEAVES, _extend, max_leaves=6)
_DAYS = 300


@settings(
    max_examples=200,
    deadline=None,
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.too_slow],
)
@given(
    tree=_TREES,
    t=st.integers(min_value=30, max_value=_DAYS - 2),
    seed=st.integers(min_value=0, max_value=10_000),
    missing=st.sampled_from([0.0, 0.03]),
    columns=st.sampled_from([(0, 2, 3, 5, 7), _ALL, (3,), (1, 6)]),
)
def test_no_lookahead_property(
    tree: Node, t: int, seed: int, missing: float, columns: tuple[int, ...]
) -> None:
    """Rows up to t do not change when total[t:], funding[t:], yields[t+1:] become noise."""
    rng = np.random.default_rng(seed)
    market = _random_market(rng, _DAYS, missing)
    before = evaluate(tree, market, columns)
    assume(np.isfinite(before[: t + 1]).any())  # an all-nan prefix cannot show a lookahead
    after = evaluate(tree, _perturbed(market, t, rng), columns)
    assert not np.isinf(before).any()
    np.testing.assert_array_equal(before[: t + 1], after[: t + 1])


def _naive(name: str, series: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    """Compute each windowed operator from its definition, one window at a time."""
    out = np.full(len(series), np.nan)
    for t in range(window - 1, len(series)):
        win = series[t - window + 1 : t + 1]
        if np.isnan(win).any():
            continue
        today = win[-1]
        std = np.nan if window == 1 else (0.0 if win.max() == win.min() else win.std(ddof=1))
        if name == "ts_sum":
            out[t] = win.sum()
        elif name == "ts_mean":
            out[t] = win.mean()
        elif name == "ts_std":
            out[t] = std
        elif name == "ts_zscore":
            out[t] = (today - win.mean()) / std if std > 0.0 else np.nan
        else:  # ts_rank
            below, equal = np.sum(win < today), np.sum(win == today)
            out[t] = 0.5 if window == 1 else (below + (equal - 1) / 2.0) / (window - 1)
    return out


@pytest.mark.parametrize("window", [1, 2, 5, 32, 33, 60, 250])
@pytest.mark.parametrize("name", ["ts_sum", "ts_mean", "ts_std", "ts_zscore", "ts_rank"])
def test_windowed_operators_match_the_definitions(name: str, window: int) -> None:
    """Direct (window <= 32) and block-sum (longer) operators agree with the definitions.

    The relative tolerance is 1e-7. The block sums are centred within about two windows of
    the data, so their absolute error is about ``eps * drift^2`` (1e-16 times a variance-sized
    quantity), a relative error of 1e-12 or better on the standard deviation of a window
    whose spread is the size of its drift; 1e-7 leaves five orders of margin.
    """
    market = _random_market(np.random.default_rng(5), 400, 0.01)
    market.yields[150:170] = 4.25  # a constant stretch: std 0, ts_zscore nan, ranks tie
    market.yields[300:310, 2] = np.round(market.yields[300:310, 2], 1)  # some ties
    out = evaluate(Call(name, (Ref("yield", 0), Number(float(window), 0, 0)), 0), market, _ALL)
    for j in range(8):
        expected = _naive(name, market.yields[:, j], window)
        np.testing.assert_allclose(out[:, j], expected, rtol=1e-7, atol=1e-9, err_msg=f"col {j}")
    if not (window == 1 and name in {"ts_std", "ts_zscore"}):  # nan by definition
        assert np.isfinite(out).any()


def test_long_windows_on_full_history_are_fast() -> None:
    """Nine thousand days with 2520-day windows: O(D) operators, not O(D * window).

    The windowed version took over ten seconds for this chain; the bound is wide on purpose.
    """
    market = _random_market(np.random.default_rng(3), 9000, 0.0)
    tree = parse("ts_zscore(ts_mean(ts_std(yield, 2520), 2520), 2520) + ts_sum(yield, 2520)")
    start = time.perf_counter()
    out = evaluate(tree, market, _ALL)
    assert time.perf_counter() - start < 3.0
    assert np.isfinite(out[-1]).all()


def _step_market(levels: list[float], lengths: list[int]) -> MarketHistory:
    """Return a market whose every yield column follows one piecewise-constant series."""
    market = _random_market(np.random.default_rng(2), sum(lengths), 0.0)
    market.yields[:] = np.repeat(levels, lengths)[:, None]
    return market


@pytest.mark.parametrize("window", [40, 60])
def test_constant_windows_are_exact_on_the_block_path(window: int) -> None:
    """A window of equal values gives its value as the mean, w times it as the sum, std 0.

    The step series 0.2, 0.7, 0.3 puts block centres on other levels than the final stretch.
    """
    market = _step_market([0.2, 0.7, 0.3], [100, 100, 130])
    last = np.arange(330) >= 200 + window - 1  # windows lying wholly in the 0.3 stretch
    for name, expected in (
        ("ts_mean", 0.3),
        ("ts_sum", window * 0.3),
        ("ts_std", 0.0),
    ):
        out = _run(f"{name}(yield, {window})", market)
        assert (out[last] == expected).all(), name
    assert np.isnan(_run(f"ts_zscore(yield, {window})", market)[last]).all()


def test_zscore_of_a_mean_of_a_step_series_is_nan_exactly_where_it_must_be() -> None:
    """ts_zscore(ts_mean(x, 60), 20) is nan iff x was constant over the last 60 + 19 days."""
    lengths = [100, 100, 130]
    market = _step_market([0.2, 0.7, 0.3], lengths)
    series = np.repeat([0.2, 0.7, 0.3], lengths)
    out = _run("ts_zscore(ts_mean(yield, 60), 20)", market)
    span = 60 + 20 - 1
    for t in range(len(series)):
        flat = (
            t < span - 1 or series[t - span + 1 : t + 1].max() == series[t - span + 1 : t + 1].min()
        )
        assert np.isnan(out[t]).all() == flat, t
        assert np.isnan(out[t]).any() == flat, t


@pytest.mark.parametrize("name", ["ts_mean", "ts_sum", "ts_std", "ts_zscore"])
@pytest.mark.parametrize("window", [40, 60])
def test_spikes_on_centres_and_across_nan_gaps_do_not_cost_accuracy(name: str, window: int) -> None:
    """Windows next to a 1e6 spike, with a spike on a block's centre row, match the definition.

    Daily noise is 1e-3, so a block-sum variance (error about eps * 1e12) would be pure noise;
    the suspect cells are recomputed exactly and agree to a relative 1e-6.
    """
    rng = np.random.default_rng(9)
    market = _random_market(rng, 400, 0.0)
    column = 1e-3 * rng.normal(size=400)
    column[window - 1] = 1e6  # the centre row of block 1
    column[199] = 1e6  # the stale centre across the gap below
    column[200:260] = np.nan
    market.yields[:, 0] = column
    out = _run(f"{name}(yield, {window})", market)[:, 0]
    expected = _naive(name, column, window)
    np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-12)
    assert np.isfinite(out[260 + window :]).all()
