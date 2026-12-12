r"""Hedging a row of raw formula values against parallel and slope moves of the curve.

The raw values are one per selected maturity per day; a non-finite cell means "no view"
(or no tradeable maturity) that day and stays exactly zero, outside every hedge.

References
----------
.. [1] Litterman, R. and Scheinkman, J. (1991), "Common Factors Affecting Bond Returns",
   *Journal of Fixed Income* 1(1), 54-61.
.. [2] Strang, G., *Linear Algebra and Its Applications*, 4th ed., Thomson, 2006, §3.3
   (projection onto a column space: :math:`P = B(B^\top B)^{-1}B^\top`).
"""

from __future__ import annotations

from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from backtestlab.factors import TrailingFactors

HedgeMode = Literal["none", "parallel", "parallel_slope"]

Array = NDArray[np.float64]

_MIN_MATURITIES: dict[str, int] = {"parallel": 2, "parallel_slope": 3}
_PROJECTED_FACTORS = 2  # level and slope
_SINGULAR = 1e-12
_RAW_NDIM = 2


def _check(
    raw: Array, mode: HedgeMode, factors: TrailingFactors | None, labels: tuple[str, ...]
) -> None:
    if mode not in get_args(HedgeMode):
        msg = f"hedge mode must be one of {get_args(HedgeMode)}; got {mode!r}"
        raise ValueError(msg)
    if raw.ndim != _RAW_NDIM or len(labels) != raw.shape[1]:
        msg = (
            f"labels has {len(labels)} entries but raw has shape {raw.shape} (one label per column)"
        )
        raise ValueError(msg)
    needed = _MIN_MATURITIES.get(mode, 0)
    if len(labels) < needed:
        shown = ", ".join(labels) if labels else "none"
        msg = f"hedge {mode!r} needs at least {needed} maturities; {len(labels)} selected: {shown}"
        raise ValueError(msg)
    if mode == "parallel_slope":
        if factors is None:
            msg = "hedge 'parallel_slope' needs trailing factors; got factors=None"
            raise ValueError(msg)
        expected = (raw.shape[0], 3, raw.shape[1])
        if factors.loadings.shape != expected:
            msg = (
                f"hedge 'parallel_slope': factors.loadings has shape {factors.loadings.shape}, "
                f"expected {expected} (days x 3 x selected maturities)"
            )
            raise ValueError(msg)


def _parallel(values: Array, finite: Array) -> Array:
    """Subtract each row's mean over its finite cells; rows with fewer than two are flat."""
    count = finite.sum(axis=1)
    mean = values.sum(axis=1) / np.maximum(count, 1)
    out: Array = np.where(finite, values - mean[:, None], 0.0)
    out[count < _MIN_MATURITIES["parallel"]] = 0.0
    return out


def _parallel_slope(values: Array, finite: Array, loadings: Array) -> Array:
    """Project each row off its PC1 and PC2 loadings, restricted to the finite cells."""
    basis = np.where(finite[:, None, :], loadings[:, :_PROJECTED_FACTORS, :], 0.0)
    usable = (finite.sum(axis=1) >= _MIN_MATURITIES["parallel_slope"]) & ~np.isnan(basis).any(
        axis=(1, 2)
    )
    basis = np.where(usable[:, None, None], basis, 0.0)
    gram = basis @ basis.transpose(0, 2, 1)  # B^T B in the loadings-as-rows layout
    det = np.linalg.det(gram)
    usable &= np.abs(det) > _SINGULAR
    gram = np.where(usable[:, None, None], gram, np.eye(_PROJECTED_FACTORS))
    exposure = np.einsum("dkm,dm->dk", basis, values)
    coefficients = np.linalg.solve(gram, exposure[:, :, None])[:, :, 0]
    out: Array = values - np.einsum("dkm,dk->dm", basis, coefficients)
    out[~usable] = 0.0
    return out


def hedge(
    raw: Array, mode: HedgeMode, factors: TrailingFactors | None, labels: tuple[str, ...]
) -> Array:
    r"""Return the raw values with parallel (and slope) exposure removed, row by row.

    Per row, only the finite cells take part; the others are 0 in and 0 out. With
    :math:`w` the finite raw values, :math:`m` their count and :math:`B` the
    :math:`m \times 2` matrix whose columns are the level and slope loadings of those cells:

    .. math::
        \text{none: } w, \qquad
        \text{parallel: } w - \bar w, \qquad
        \text{parallel\_slope: } w - B (B^\top B)^{-1} B^\top w

    so ``parallel`` rows sum to zero and ``parallel_slope`` rows are orthogonal to both
    loadings (Strang [2]; level and slope after Litterman and Scheinkman [1]). A row is
    flat when it has too few finite cells (fewer than 2 for ``parallel``, 3 for
    ``parallel_slope``) or when its loadings are ``nan`` (before the first fit).

    Parameters
    ----------
    raw
        ``D x M`` formula values; non-finite means no view.
    mode
        ``"none"``, ``"parallel"`` or ``"parallel_slope"``.
    factors
        Required for ``parallel_slope`` (``loadings`` of shape ``D x 3 x M``).
    labels
        The selected tenor labels, one per column; used in error messages.

    Raises
    ------
    ValueError
        If the mode is unknown, ``len(labels) != M``, fewer maturities are selected than
        the mode needs, or ``parallel_slope`` lacks matching factors; the message names the
        mode and the values.

    References
    ----------
    .. [1] Litterman and Scheinkman (1991), *Journal of Fixed Income* 1(1), 54-61.
    .. [2] Strang, *Linear Algebra and Its Applications*, 4th ed., §3.3.
    """
    _check(raw, mode, factors, labels)
    finite = np.isfinite(raw)
    values: Array = np.where(finite, raw, 0.0)
    if mode == "none":
        return values
    if mode == "parallel" or factors is None:
        return _parallel(values, finite)
    return _parallel_slope(values, finite, factors.loadings)
