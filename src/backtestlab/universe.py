"""The tenors a backtest may trade, in maturity order.

The universe is the eight U.S. Treasury par-yield maturities that have a continuous
published history: 3 Mo to 10 Yr. The optional 20 Yr and 30 Yr are out of scope.

References
----------
.. [1] U.S. Department of the Treasury, *Treasury Yield Curve Methodology* (Interest
   Rate Statistics, Daily Treasury Par Yield Curve Rates).
"""

from collections.abc import Sequence

from bondlab.data.treasury import TENORS, Tenor

_LABELS = ("3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr")

UNIVERSE: tuple[Tenor, ...] = tuple(TENORS[label] for label in _LABELS)


def select(labels: Sequence[str]) -> tuple[int, ...]:
    """Return the universe column index of each label, in maturity order.

    ``select(labels)`` is the sorted tuple ``(i for i, t in enumerate(UNIVERSE) if t.label
    in labels)``: the order the caller lists the labels in does not matter.

    Parameters
    ----------
    labels
        Tenor labels such as ``"2 Yr"``. Must be non-empty, known and distinct.

    Returns
    -------
    tuple[int, ...]
        Increasing column indices into ``UNIVERSE``.

    Raises
    ------
    ValueError
        If ``labels`` is empty, repeats a label, or names a label outside the universe.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Treasury Yield Curve Methodology*: the
       published maturities that define the columns.
    """
    valid = [t.label for t in UNIVERSE]
    if not labels:
        msg = f"selection is empty; choose at least one of {valid}"
        raise ValueError(msg)
    unknown = [label for label in labels if label not in valid]
    if unknown:
        msg = f"unknown tenor label(s) {unknown}; valid labels are {valid}"
        raise ValueError(msg)
    repeated = sorted({label for label in labels if labels.count(label) > 1})
    if repeated:
        msg = f"repeated tenor label(s) {repeated} in selection {list(labels)}"
        raise ValueError(msg)
    return tuple(i for i, label in enumerate(valid) if label in labels)
