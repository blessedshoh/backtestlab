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
    # In units of the row's largest |value|, 6: (1/6, 2/6, 1) minus its mean, 1/2.
    raw = np.array([[1.0, 2.0, 6.0]])
    out = hedge(raw, "parallel", None, _LABELS8[:3])
    np.testing.assert_allclose(out, [[-2.0 / 6, -1.0 / 6, 3.0 / 6]], atol=1e-15)


def test_none_keeps_values_and_zeroes_nan() -> None:
    raw = np.array([[1.0, _NAN, -3.0]])
    out = hedge(raw, "none", None, _LABELS8[:3])
    np.testing.assert_array_equal(out, [[1.0 / 3.0, 0.0, -1.0]])


def test_parallel_nan_cell_stays_zero_and_rest_hedged_over_finite() -> None:
    raw = np.array([[1.0, _NAN, 5.0, 3.0]])
    out = hedge(raw, "parallel", None, _LABELS8[:4])
    # mean of the finite cells {1, 5, 3} is 3; the row is in units of its largest, 5
    np.testing.assert_allclose(out, [[-0.4, 0.0, 0.4, 0.0]], atol=1e-15)
    assert out[0, 1] == 0.0


def test_rows_are_scaled_by_their_largest_value() -> None:
    """Each row is divided by its largest |finite value| first: ``c w`` hedges like ``w``."""
    raw = _rng_raw(rows=10, cols=5)
    for mode, factors in (("parallel", None), ("parallel_slope", _orthonormal_factors(10, 5))):
        base = hedge(raw, cast("HedgeMode", mode), factors, _LABELS8[:5])
        for scale in (1e-300, 1e-13, 1e13, 1e307):
            np.testing.assert_allclose(
                hedge(raw * scale, cast("HedgeMode", mode), factors, _LABELS8[:5]),
                base,
                rtol=1e-12,
                atol=1e-15,
                err_msg=f"{mode} {scale}",
            )


@pytest.mark.parametrize("value", [1.0, 0.1, 123.456789, 4.7e5, 1e-200, 1.6e308])
def test_parallel_of_a_broadcast_row_is_exactly_flat(value: float) -> None:
    """A row equal across maturities has no view once the level is hedged: exactly 0."""
    raw = np.full((3, 8), value)
    raw[1] = -value
    raw[2, 3] = _NAN
    np.testing.assert_array_equal(hedge(raw, "parallel", None, _LABELS8), 0.0)


def test_rounding_residue_of_the_hedge_is_flat() -> None:
    """A row whose hedged part is rounding (below 1e-9 of the row) is flat, not a view.

    Each row of ``raw`` is ``a + b * loading`` exactly in the span of the level and slope
    loadings, plus a residual of relative size ``r``. The projection leaves
    ``r * (residual direction)``: below the 1e-9 threshold (``r = 1e-12``) the row is
    flat, above it (``r = 1e-6``) it is kept.
    """
    factors = _orthonormal_factors(2, 5)
    level, slope, third = factors.loadings[0]
    raw = np.vstack(
        [
            300.0 * level - 70.0 * slope + 1e-12 * 300.0 * third,
            300.0 * level - 70.0 * slope + 1e-6 * 300.0 * third,
        ]
    )
    out = hedge(raw, "parallel_slope", factors, _LABELS8[:5])
    np.testing.assert_array_equal(out[0], 0.0)
    assert np.abs(out[1]).sum() > 0.0


def test_parallel_slope_singular_gram_is_flat() -> None:
    """Level and slope loadings that are parallel over the finite cells cannot be hedged."""
    loadings = np.zeros((1, 3, 4))
    loadings[0, 0] = [0.5, 0.5, 0.5, 0.5]
    loadings[0, 1] = [0.5, 0.5, 0.5, 0.5]
    loadings[0, 2] = [0.5, -0.5, 0.5, -0.5]
    factors = TrailingFactors(loadings=loadings, scores=np.full((1, 3), np.nan))
    out = hedge(np.array([[1.0, 2.0, 3.0, 5.0]]), "parallel_slope", factors, _LABELS8[:4])
    np.testing.assert_array_equal(out, 0.0)


def test_huge_and_overflowing_rows_raise_nothing() -> None:
    """Values near the float limit hedge like any others; non-finite ones are no view."""
    raw = np.array([[1.7e308, 1.0e308, -1.7e308], [np.inf, 1.0, 2.0], [np.inf, -np.inf, _NAN]])
    out = hedge(raw, "parallel", None, _LABELS8[:3])  # a RuntimeWarning would fail the test
    assert np.isfinite(out).all()
    mean = (1.0 + 1.0e308 / 1.7e308 - 1.0) / 3.0
    np.testing.assert_allclose(out[0], [1.0 - mean, 1.0e308 / 1.7e308 - mean, -1.0 - mean])
    np.testing.assert_allclose(out[1], [0.0, -0.25, 0.25])
    np.testing.assert_array_equal(out[2], 0.0)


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
    # B = first two unit vectors of R^4: the projection just zeroes cells 0 and 1 (of the
    # row in units of its largest |value|, 7).
    loadings = np.zeros((1, 3, 4))
    loadings[0, 0, 0] = 1.0
    loadings[0, 1, 1] = 1.0
    loadings[0, 2, 2] = 1.0
    factors = TrailingFactors(loadings=loadings, scores=np.full((1, 3), np.nan))
    raw = np.array([[7.0, -2.0, 3.0, 5.0]])
    out = hedge(raw, "parallel_slope", factors, _LABELS8[:4])
    np.testing.assert_allclose(out, [[0.0, 0.0, 3.0 / 7.0, 5.0 / 7.0]], atol=1e-15)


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
