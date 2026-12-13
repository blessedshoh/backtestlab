"""Sizing: every active row's gross is the book; flat rows stay flat."""

import numpy as np
import pytest

from backtestlab.hedge import hedge
from backtestlab.sizing import size


def test_size_gross_is_book() -> None:
    hedged = hedge(np.random.default_rng(7).normal(size=(50, 6)), "parallel", None, ("a",) * 6)
    out = size(hedged, 10_000.0)
    np.testing.assert_allclose(np.abs(out).sum(axis=1), 10_000.0, rtol=1e-12)


def test_size_hand_worked_and_sign_preserved() -> None:
    out = size(np.array([[1.0, -3.0]]), 8.0)
    np.testing.assert_allclose(out, [[2.0, -6.0]], atol=1e-12)


def test_default_book_is_ten_thousand() -> None:
    out = size(np.array([[1.0, 1.0]]))
    np.testing.assert_allclose(out, [[5_000.0, 5_000.0]])


def test_only_an_all_zero_row_is_flat() -> None:
    """A row is a view however small its values: scaling is relative, never absolute."""
    hedged = np.array([[0.0, 0.0, 0.0], [1e-13, -1e-13, 0.0], [1.0, -1.0, 0.0]])
    out = size(hedged)
    np.testing.assert_array_equal(out[0], 0.0)
    np.testing.assert_allclose(out[1], [5_000.0, -5_000.0, 0.0], rtol=1e-15)
    np.testing.assert_allclose(out[2], [5_000.0, -5_000.0, 0.0], rtol=1e-15)


def test_size_is_scale_free_from_tiny_to_huge() -> None:
    """``w`` and ``c w`` give the same book for any ``c > 0`` (no overflow near 1e308)."""
    row = np.array([[3.0, -1.0, 0.5, 0.0]])
    expected = 10_000.0 * row / 4.5
    for scale in (1e-300, 1e-13, 1.0, 1e300, 1e307):
        np.testing.assert_allclose(size(row * scale), expected, rtol=1e-14, err_msg=str(scale))
    huge = np.array([[1.7e308, -1.7e308]])
    np.testing.assert_allclose(size(huge), [[5_000.0, -5_000.0]], rtol=1e-15)


def test_bad_book_is_rejected() -> None:
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="book_dv01"):
            size(np.ones((2, 2)), bad)


def test_non_finite_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        size(np.array([[1.0, float("nan")]]))
