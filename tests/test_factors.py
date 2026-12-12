"""Trailing PCA factors: no lookahead, monthly refits, closed-form worlds."""

import math
from datetime import date, timedelta

import numpy as np
import pytest
from numpy.typing import NDArray

from backtestlab.factors import trailing_factors
from backtestlab.market import MarketHistory
from backtestlab.universe import UNIVERSE

_WINDOW = 61
_COLUMNS = (0, 3, 7)
_START = date(2026, 1, 1)
# With consecutive calendar days from 2026-01-01 the month starts are day 31 (Feb 1),
# 59 (Mar 1), 90 (Apr 1), 120 (May 1) and 151 (Jun 1). The first with a full 61-day
# window is Apr 1: its window is days 30..90.
_APRIL = 90
_MAY = 120


def _market(yields: NDArray[np.float64]) -> MarketHistory:
    """Return a history with the given percent yields; only ``days`` and ``yields`` matter here."""
    n = yields.shape[0]
    empty = np.full((n, len(UNIVERSE)), np.nan)
    return MarketHistory(
        days=tuple(_START + timedelta(days=i) for i in range(n)),
        yields=yields,
        total=empty,
        carry_roll=empty.copy(),
        rates=empty.copy(),
        dv01=empty.copy(),
        funding=np.full(n, np.nan),
    )


def _random_world(n: int = 160, seed: int = 1) -> NDArray[np.float64]:
    """Independent random-walk yields per tenor, in percent, around 4 %."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0, 0.05, size=(n, len(UNIVERSE)))
    return np.asarray(4.0 + np.cumsum(steps, axis=0), dtype=np.float64)


def _parallel_world(n: int = 160, seed: int = 2) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return yields that only ever shift in parallel: ``y[t, j] = base[j] + s[t]``, in percent."""
    rng = np.random.default_rng(seed)
    s = np.cumsum(rng.normal(0.0, 0.05, size=n))
    base = np.linspace(3.5, 4.5, len(UNIVERSE))
    return base[None, :] + s[:, None], s


def test_no_lookahead() -> None:
    yields = _random_world()
    base = trailing_factors(_market(yields), _COLUMNS, _WINDOW)
    for t in (_APRIL - 1, _APRIL + 5, _MAY, _MAY + 7):
        changed = yields.copy()
        changed[t + 1 :] += np.random.default_rng(99).normal(0.0, 1.0, changed[t + 1 :].shape)
        other = trailing_factors(_market(changed), _COLUMNS, _WINDOW)
        np.testing.assert_array_equal(other.loadings[: t + 1], base.loadings[: t + 1])
        np.testing.assert_array_equal(other.scores[: t + 1], base.scores[: t + 1])


def test_loadings_constant_within_a_month() -> None:
    factors = trailing_factors(_market(_random_world()), _COLUMNS, _WINDOW)
    assert factors.loadings.shape == (160, 3, 3)
    assert factors.scores.shape == (160, 3)
    assert np.isnan(factors.loadings[:_APRIL]).all()
    assert np.isnan(factors.scores[:_APRIL]).all()
    for d in range(_APRIL, _MAY):
        np.testing.assert_array_equal(factors.loadings[d], factors.loadings[_APRIL])
    assert not np.isnan(factors.loadings[_APRIL:]).any()
    # A new month brings a refit: the loadings of independent noise move.
    assert not np.allclose(factors.loadings[_MAY], factors.loadings[_APRIL])


def test_level_of_a_parallel_world() -> None:
    yields, _ = _parallel_world()
    factors = trailing_factors(_market(yields), _COLUMNS, _WINDOW)
    expected = np.full(3, 1.0 / math.sqrt(3.0))
    for d in (_APRIL, _APRIL + 10, _MAY, 159):
        np.testing.assert_allclose(factors.loadings[d, 0], expected, atol=1e-8)


def test_scores_match_the_hand_worked_parallel_world() -> None:
    # y[t, j] - window mean_j = s[t] - mean(s over window) for every column, so with the
    # level loading 1/sqrt(3) on each of 3 columns the level score is
    # 100 * 3 * (1/sqrt(3)) * (s[t] - mean(s[window])) = 100 * sqrt(3) * (s[t] - s_bar).
    yields, s = _parallel_world()
    factors = trailing_factors(_market(yields), _COLUMNS, _WINDOW)
    s_bar = s[_APRIL - _WINDOW + 1 : _APRIL + 1].mean()
    for d in (_APRIL, _APRIL + 4, _MAY - 1):
        np.testing.assert_allclose(
            factors.scores[d, 0], 100.0 * math.sqrt(3.0) * (s[d] - s_bar), atol=1e-8
        )
    s_bar_may = s[_MAY - _WINDOW + 1 : _MAY + 1].mean()
    np.testing.assert_allclose(
        factors.scores[_MAY + 3, 0], 100.0 * math.sqrt(3.0) * (s[_MAY + 3] - s_bar_may), atol=1e-8
    )
    # No slope or curvature moves exist, so those scores are zero.
    np.testing.assert_allclose(factors.scores[_APRIL:, 1:], 0.0, atol=1e-6)


def test_one_column_has_only_a_level() -> None:
    factors = trailing_factors(_market(_random_world()), (5,), _WINDOW)
    assert factors.loadings.shape == (160, 3, 1)
    np.testing.assert_allclose(factors.loadings[_APRIL:, 0, 0], 1.0, atol=1e-12)
    assert np.isnan(factors.loadings[:, 1:]).all()
    assert np.isnan(factors.scores[:, 1:]).all()
    assert not np.isnan(factors.scores[_APRIL:, 0]).any()
    assert np.isnan(factors.scores[:_APRIL, 0]).all()


def test_one_column_score_is_the_demeaned_yield_in_bp() -> None:
    yields = _random_world()
    factors = trailing_factors(_market(yields), (5,), _WINDOW)
    mean = yields[_APRIL - _WINDOW + 1 : _APRIL + 1, 5].mean()
    np.testing.assert_allclose(
        factors.scores[_APRIL + 2, 0], 100.0 * (yields[_APRIL + 2, 5] - mean), atol=1e-8
    )


def test_two_columns_have_level_and_slope() -> None:
    yields, _ = _parallel_world()
    factors = trailing_factors(_market(yields), (1, 6), _WINDOW)
    assert factors.loadings.shape == (160, 3, 2)
    assert np.isnan(factors.loadings[:, 2]).all()
    assert np.isnan(factors.scores[:, 2]).all()
    level = factors.loadings[_APRIL:, 0]
    np.testing.assert_allclose(level, 1.0 / math.sqrt(2.0), atol=1e-8)
    slope = factors.loadings[_APRIL:, 1]
    assert (slope[:, 1] - slope[:, 0] > 0.0).all()
    np.testing.assert_allclose(np.linalg.norm(slope, axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose((level * slope).sum(axis=1), 0.0, atol=1e-8)
    assert not np.isnan(factors.scores[_APRIL:, :2]).any()


def test_a_gap_inside_the_window_keeps_the_previous_fit() -> None:
    clean = _random_world()
    gappy = clean.copy()
    gappy[100, 3] = np.nan  # inside the May 1 window (60..120) and the Jun 1 one (91..151)
    base = trailing_factors(_market(clean), _COLUMNS, _WINDOW)
    kept = trailing_factors(_market(gappy), _COLUMNS, _WINDOW)
    np.testing.assert_array_equal(kept.loadings[:_MAY], base.loadings[:_MAY])
    for d in range(_MAY, 160):
        np.testing.assert_array_equal(kept.loadings[d], base.loadings[_APRIL])
    assert not np.allclose(base.loadings[_MAY], base.loadings[_APRIL])
    # The day with the missing yield has no score; its neighbours do.
    assert np.isnan(kept.scores[100]).all()
    assert not np.isnan(kept.scores[99]).any()
    assert not np.isnan(kept.scores[101]).any()


def test_window_below_the_minimum_names_both_numbers() -> None:
    market = _market(_random_world())
    with pytest.raises(ValueError, match=r"window 60.*at least 61"):
        trailing_factors(market, _COLUMNS, 60)
    # Eight columns need max(60, 24) + 1 = 61 as well; 21 columns would need more.
    trailing_factors(market, tuple(range(8)), 61)


@pytest.mark.parametrize("columns", [(), (1, 1), (3, 1), (-1, 2), (0, 8)])
def test_bad_columns_are_rejected(columns: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="columns"):
        trailing_factors(_market(_random_world()), columns, _WINDOW)
