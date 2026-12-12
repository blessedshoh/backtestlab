"""Hedging: closed-form exposures, nan cells stay at zero, flat rows before the first fit."""

from datetime import date, timedelta
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from backtestlab.factors import TrailingFactors, trailing_factors
from backtestlab.hedge import HedgeMode, hedge
from backtestlab.market import MarketHistory
from backtestlab.universe import UNIVERSE

_LABELS8 = tuple(t.label for t in UNIVERSE)
_NAN = float("nan")


def _rng_raw(rows: int = 40, cols: int = 8, seed: int = 3) -> NDArray[np.float64]:
    return np.random.default_rng(seed).normal(size=(rows, cols))


def _orthonormal_factors(rows: int, cols: int, seed: int = 4) -> TrailingFactors:
    """Return loadings that are the same orthonormal frame on every day (QR of a random matrix)."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(cols, 3)))
    loadings = np.broadcast_to(q.T, (rows, 3, cols)).copy()
    return TrailingFactors(loadings=loadings, scores=np.full((rows, 3), np.nan))


def test_parallel_rows_sum_to_zero() -> None:
    raw = _rng_raw()
    out = hedge(raw, "parallel", None, _LABELS8)
    np.testing.assert_allclose(out.sum(axis=1), 0.0, atol=1e-10)


def test_parallel_hand_worked() -> None:
    raw = np.array([[1.0, 2.0, 6.0]])
    out = hedge(raw, "parallel", None, _LABELS8[:3])
    np.testing.assert_allclose(out, [[-2.0, -1.0, 3.0]], atol=1e-12)


def test_none_keeps_values_and_zeroes_nan() -> None:
    raw = np.array([[1.0, _NAN, -3.0]])
    out = hedge(raw, "none", None, _LABELS8[:3])
    np.testing.assert_array_equal(out, [[1.0, 0.0, -3.0]])


def test_parallel_nan_cell_stays_zero_and_rest_hedged_over_finite() -> None:
    raw = np.array([[1.0, _NAN, 5.0, 3.0]])
    out = hedge(raw, "parallel", None, _LABELS8[:4])
    # mean of the finite cells {1, 5, 3} is 3
    np.testing.assert_allclose(out, [[-2.0, 0.0, 2.0, 0.0]], atol=1e-12)
    assert out[0, 1] == 0.0


def test_parallel_row_with_one_finite_cell_is_flat() -> None:
    raw = np.array([[_NAN, 4.0, _NAN]])
    np.testing.assert_array_equal(hedge(raw, "parallel", None, _LABELS8[:3]), [[0.0, 0.0, 0.0]])


def test_parallel_slope_has_no_pc1_pc2_exposure_on_real_loadings() -> None:
    n, start = 160, date(2026, 1, 1)
    rng = np.random.default_rng(5)
    yields = 4.0 + np.cumsum(rng.normal(0.0, 0.05, size=(n, len(UNIVERSE))), axis=0)
    empty = np.full((n, len(UNIVERSE)), np.nan)
    market = MarketHistory(
        days=tuple(start + timedelta(days=i) for i in range(n)),
        yields=yields,
        total=empty,
        carry_roll=empty.copy(),
        rates=empty.copy(),
        dv01=empty.copy(),
        funding=np.full(n, np.nan),
    )
    columns = (0, 2, 3, 5, 7)
    factors = trailing_factors(market, columns, 61)
    raw = rng.normal(size=(n, len(columns)))
    out = hedge(raw, "parallel_slope", factors, tuple(UNIVERSE[c].label for c in columns))
    fitted = ~np.isnan(factors.loadings[:, 0, 0])
    assert fitted.any()
    exposure = np.einsum("dkm,dm->dk", factors.loadings[:, :2, :], out)[fitted]
    np.testing.assert_allclose(exposure, 0.0, atol=1e-10)
    np.testing.assert_array_equal(out[~fitted], 0.0)


def test_parallel_slope_has_no_pc1_pc2_exposure() -> None:
    raw = _rng_raw(cols=5)
    factors = _orthonormal_factors(raw.shape[0], 5)
    out = hedge(raw, "parallel_slope", factors, _LABELS8[:5])
    exposure = np.einsum("dkm,dm->dk", factors.loadings[:, :2, :], out)
    np.testing.assert_allclose(exposure, 0.0, atol=1e-10)


def test_parallel_slope_orthonormal_closed_form() -> None:
    # B = first two unit vectors of R^4: the projection just zeroes cells 0 and 1.
    loadings = np.zeros((1, 3, 4))
    loadings[0, 0, 0] = 1.0
    loadings[0, 1, 1] = 1.0
    loadings[0, 2, 2] = 1.0
    factors = TrailingFactors(loadings=loadings, scores=np.full((1, 3), np.nan))
    raw = np.array([[7.0, -2.0, 3.0, 5.0]])
    out = hedge(raw, "parallel_slope", factors, _LABELS8[:4])
    np.testing.assert_allclose(out, [[0.0, 0.0, 3.0, 5.0]], atol=1e-12)


def test_parallel_slope_nan_cell_stays_zero_and_exposure_over_finite() -> None:
    raw = _rng_raw(rows=20, cols=6)
    raw[:, 2] = _NAN
    factors = _orthonormal_factors(20, 6)
    out = hedge(raw, "parallel_slope", factors, _LABELS8[:6])
    np.testing.assert_array_equal(out[:, 2], 0.0)
    finite = [0, 1, 3, 4, 5]
    exposure = np.einsum("dkm,dm->dk", factors.loadings[:, :2, :][:, :, finite], out[:, finite])
    np.testing.assert_allclose(exposure, 0.0, atol=1e-10)
    assert np.abs(out).sum() > 0.0


def test_parallel_slope_row_with_two_finite_cells_is_flat() -> None:
    raw = np.array([[1.0, _NAN, 2.0, _NAN]])
    factors = _orthonormal_factors(1, 4)
    np.testing.assert_array_equal(
        hedge(raw, "parallel_slope", factors, _LABELS8[:4]), np.zeros((1, 4))
    )


def test_parallel_slope_flat_before_first_fit() -> None:
    raw = _rng_raw(rows=6, cols=4)
    factors = _orthonormal_factors(6, 4)
    factors.loadings[:3] = np.nan
    out = hedge(raw, "parallel_slope", factors, _LABELS8[:4])
    np.testing.assert_array_equal(out[:3], 0.0)
    assert np.abs(out[3:]).sum() > 0.0


def test_hedge_needs_enough_maturities() -> None:
    raw = np.ones((3, 1))
    with pytest.raises(
        ValueError, match=r"hedge 'parallel' needs at least 2 maturities; 1 selected: 10 Yr"
    ):
        hedge(raw, "parallel", None, ("10 Yr",))
    with pytest.raises(
        ValueError,
        match=r"hedge 'parallel_slope' needs at least 3 maturities; 2 selected: 2 Yr, 5 Yr",
    ):
        hedge(np.ones((3, 2)), "parallel_slope", None, ("2 Yr", "5 Yr"))
    hedge(raw, "none", None, ("10 Yr",))


def test_parallel_slope_without_factors_names_the_mode() -> None:
    with pytest.raises(ValueError, match="parallel_slope"):
        hedge(np.ones((3, 4)), "parallel_slope", None, _LABELS8[:4])


def test_factor_shape_mismatch_and_label_mismatch() -> None:
    with pytest.raises(ValueError, match="loadings"):
        hedge(np.ones((3, 4)), "parallel_slope", _orthonormal_factors(3, 5), _LABELS8[:4])
    with pytest.raises(ValueError, match="labels"):
        hedge(np.ones((3, 4)), "parallel", None, _LABELS8[:3])


def test_unknown_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="mode"):
        hedge(np.ones((3, 4)), cast("HedgeMode", "bogus"), None, _LABELS8[:4])
