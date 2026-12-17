r"""Hedging a row of raw formula values against parallel and slope moves of the curve.

The raw values are one per selected maturity per day; a non-finite cell means "no view"
(or no tradeable maturity) that day and stays exactly zero, outside every hedge.

References
----------
.. [1] Litterman, R. and Scheinkman, J. (1991), "Common Factors Affecting Bond Returns",
   *Journal of Fixed Income* 1(1), 54-61.
.. [2] Strang, G., *Linear Algebra and Its Applications*, 4th ed., Thomson, 2006, §3.3
   (projection onto a column space: :math:`P = B(B^\top B)^{-1}B^\top`).
.. [3] Higham, N. J., *Accuracy and Stability of Numerical Algorithms*, 2nd ed., SIAM,
   2002, ch. 4 (rounding error of a sum) and ch. 20 (least squares by the normal
   equations: the error grows with :math:`\kappa(B^\top B)`).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from backtestlab.factors import TrailingFactors

HedgeMode = Literal["none", "parallel", "parallel_slope"]

Array = NDArray[np.float64]

# The fewest selected maturities each hedge needs; a row with fewer finite cells is flat.
MIN_MATURITIES: Mapping[str, int] = MappingProxyType({"parallel": 2, "parallel_slope": 3})
_PROJECTED_FACTORS = 2  # level and slope
# kappa(B^T B) above this: the level and slope loadings are too close to parallel over the
# row's finite cells to separate, and the row is flat (see ``hedge``).
_MAX_CONDITION = 1e6
# A hedged row with |out|_1 <= tau * |v|_1 is rounding, not a view; tau per mode is about
# 100 times that mode's float64 rounding bound (see ``hedge``). ``none`` changes nothing,
# so it has no threshold.
_NO_VIEW: dict[str, float] = {"none": 0.0, "parallel": 1e-13, "parallel_slope": 1e-9}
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
    needed = MIN_MATURITIES.get(mode, 0)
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
    out[count < MIN_MATURITIES["parallel"]] = 0.0
    return out


def _parallel_slope(values: Array, finite: Array, loadings: Array) -> Array:
    """Project each row off its PC1 and PC2 loadings, restricted to the finite cells."""
    basis = np.where(finite[:, None, :], loadings[:, :_PROJECTED_FACTORS, :], 0.0)
    usable = (finite.sum(axis=1) >= MIN_MATURITIES["parallel_slope"]) & ~np.isnan(basis).any(
        axis=(1, 2)
    )
    basis = np.where(usable[:, None, None], basis, 0.0)
    gram = basis @ basis.transpose(0, 2, 1)  # B^T B in the loadings-as-rows layout
    # Eigenvalues of the symmetric 2 x 2 Gram matrix: half-trace -/+ the root.
    half = (gram[:, 0, 0] + gram[:, 1, 1]) / 2.0
    det = gram[:, 0, 0] * gram[:, 1, 1] - gram[:, 0, 1] * gram[:, 1, 0]
    root = np.sqrt(np.maximum(half * half - det, 0.0))
    usable &= (half - root) * _MAX_CONDITION > half + root
    gram = np.where(usable[:, None, None], gram, np.eye(_PROJECTED_FACTORS))
    exposure = np.einsum("dkm,dm->dk", basis, values)
    coefficients = np.linalg.solve(gram, exposure[:, :, None])[:, :, 0]
    out: Array = values - np.einsum("dkm,dk->dm", basis, coefficients)
    out[~usable] = 0.0
    return out


def hedge(
    raw: Array, mode: HedgeMode, factors: TrailingFactors | None, labels: tuple[str, ...]
) -> Array:
    r"""Return each row's values, in units of its largest, with parallel (and slope) removed.

    Per row, only the finite cells take part; the others are 0 in and 0 out. With
    :math:`v = w / \max_i |w_i|` the finite raw values divided by the largest of them in
    absolute value (so the hedge is scale-free and cannot overflow), :math:`m` their count
    and :math:`B` the :math:`m \times 2` matrix whose columns are the level and slope
    loadings of those cells:

    .. math::
        \text{none: } v, \qquad
        \text{parallel: } v - \bar v, \qquad
        \text{parallel\_slope: } v - B (B^\top B)^{-1} B^\top v

    so ``parallel`` rows sum to zero and ``parallel_slope`` rows are orthogonal to both
    loadings (Strang [2]; level and slope after Litterman and Scheinkman [1]). The result
    is a direction, not a size: ``size`` scales it to the book.

    A row is flat (all 0) when it has too few finite cells (fewer than 2 for ``parallel``,
    3 for ``parallel_slope``), when its loadings are ``nan`` (before the first fit) or
    their Gram matrix has a condition number :math:`\kappa(B^\top B) > 10^6` (level and
    slope not separable over those cells), and when what the hedge leaves is rounding:
    :math:`\lVert \text{out} \rVert_1 \le \tau \lVert v \rVert_1`, with :math:`\tau` set
    per mode from that mode's float64 rounding (Higham [3]). With :math:`u = 2^{-53}`,
    :math:`m \le 8` finite cells and :math:`1 \le \lVert v \rVert_1 \le m`:

    * ``parallel``, :math:`\tau = 10^{-13}`. Dividing by the peak moves :math:`v` by at
      most :math:`u \lVert v \rVert_1`; the mean is off by at most
      :math:`(\gamma_{m-1} + u) \lVert v \rVert_1 / m`, which every one of the :math:`m`
      cells inherits; each subtraction adds :math:`u |\text{out}_i|`, with
      :math:`\lVert \text{out} \rVert_1 \le 2 \lVert v \rVert_1`. In all, at most
      :math:`(m + 3) u \lVert v \rVert_1 \approx 1.2 \times 10^{-15} \lVert v \rVert_1`;
      :math:`\tau` is about 80 times that.
    * ``parallel_slope``, :math:`\tau = 10^{-9}`. The projection, solved by the normal
      equations, is off by about :math:`m u \kappa(B^\top B) \lVert v \rVert_1 \le 8
      \cdot 2^{-53} \cdot 10^6 \approx 0.9 \times 10^{-9} \lVert v \rVert_1`, above the
      ``parallel`` terms; :math:`\tau` is just above it (the condition cap makes it hold).
    * ``none``: no threshold; the row is its own view, flat only if it is all 0.

    Below its mode's :math:`\tau` a hedged row cannot be told from rounding, so it is no
    view; above it, it is a view, sized to the full book however small it is next to the
    row. So, per mode:

    * ``parallel``: a formula equal across maturities (or differing by less than about
      :math:`10^{-13}` of itself) is exactly flat.
    * ``parallel_slope``: a row is flat when it lies, to within :math:`10^{-9}` of itself,
      in the span of the level and slope loadings. A formula equal across maturities
      does **not**, in general: the level loading is not the same in every maturity, so
      the all-ones row leaves a real residual (a curvature-like direction, a few percent
      of the row on Treasury loadings), and that residual trades at full size. This is
      kept (R31): it is what the hedge asks for, not rounding.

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
    .. [3] Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd ed., ch. 4, 20.
    """
    _check(raw, mode, factors, labels)
    finite = np.isfinite(raw)
    values: Array = np.where(finite, raw, 0.0)
    peak = np.abs(values).max(axis=1, initial=0.0)
    values = values / np.where(peak > 0.0, peak, 1.0)[:, None]
    out: Array
    if mode == "none":
        out = values
    elif mode == "parallel" or factors is None:
        out = _parallel(values, finite)
    else:
        out = _parallel_slope(values, finite, factors.loadings)
    noise = np.abs(out).sum(axis=1) <= _NO_VIEW[mode] * np.abs(values).sum(axis=1)
    out[noise] = 0.0
    return out
