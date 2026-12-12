"""Scaling hedged positions to the book.

References
----------
.. [1] Fabozzi, F. J., *Fixed Income Mathematics*, 4th ed., McGraw-Hill, 2006, ch. 4
   (DV01, the dollar value of a basis point, as the position unit).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

_FLAT = 1e-12


def size(hedged: Array, book_dv01: float = 10_000.0) -> Array:
    r"""Scale each row so its gross DV01 equals the book; flat rows stay zero.

    .. math:: w'_i = B \, \frac{w_i}{\sum_j |w_j|}, \qquad \sum_i |w'_i| = B

    with :math:`B` = ``book_dv01`` (dollars per bp). A row with :math:`\sum_j |w_j| <
    10^{-12}` is returned as zeros. Hedge first, then size: scaling after hedging keeps the
    hedge exact and the gross exactly the book (Fabozzi [1] for DV01 as the unit).

    Raises
    ------
    ValueError
        If ``book_dv01`` is not a positive finite number or ``hedged`` has non-finite
        entries; the message names the value.

    References
    ----------
    .. [1] Fabozzi, *Fixed Income Mathematics*, 4th ed., ch. 4.
    """
    if not np.isfinite(book_dv01) or book_dv01 <= 0.0:
        msg = f"book_dv01 must be a positive finite number; got {book_dv01}"
        raise ValueError(msg)
    bad = int((~np.isfinite(hedged)).sum())
    if bad:
        msg = f"hedged has {bad} non-finite entries; hedge the raw values first"
        raise ValueError(msg)
    gross = np.abs(hedged).sum(axis=1)
    active = gross >= _FLAT
    scale = np.where(active, book_dv01 / np.where(active, gross, 1.0), 0.0)
    out: Array = hedged * scale[:, None]
    return out
