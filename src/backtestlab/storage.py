"""Saving and loading a ``MarketHistory`` as a compressed ``.npz`` file.

The file holds the day ordinals, the arrays and a ``header`` JSON string with the source,
method, first and last day and the format number.

References
----------
.. [1] NumPy documentation, ``numpy.savez_compressed`` and ``numpy.load`` (the ``.npz``
   archive format).
"""

import json
from datetime import date
from importlib import resources
from pathlib import Path

import numpy as np

from backtestlab.market import MarketHistory

FORMAT = 1
_DATA_PACKAGE = "backtestlab"
_DATA_DIR = "data"
_DATA_FILE = "history.npz"
_ARRAYS = ("yields", "total", "carry_roll", "rates", "dv01", "funding")


def save_history(history: MarketHistory, path: Path) -> None:
    """Write ``history`` to ``path`` as a compressed ``.npz`` with a JSON ``header``.

    The header is ``{"source", "method", "first", "last", "format": 1}``, with dates as
    ISO strings. Arrays are stored as float64, so loading gives back identical values.

    References
    ----------
    .. [1] NumPy documentation, ``numpy.savez_compressed``.
    """
    header = {
        "source": history.source,
        "method": history.method,
        "first": history.days[0].isoformat(),
        "last": history.days[-1].isoformat(),
        "format": FORMAT,
    }
    np.savez_compressed(
        path,
        header=np.array(json.dumps(header)),
        days=np.array([d.toordinal() for d in history.days], dtype=np.int64),
        **{name: getattr(history, name) for name in _ARRAYS},
    )


def load_history(path: Path) -> MarketHistory:
    """Read a history written by ``save_history``.

    Raises
    ------
    ValueError
        If the header's ``format`` is not 1 (the message names it), or the header's first
        or last day disagrees with the stored days.

    References
    ----------
    .. [1] NumPy documentation, ``numpy.load``.
    """
    with np.load(path, allow_pickle=False) as stored:
        header = json.loads(str(stored["header"]))
        if header.get("format") != FORMAT:
            msg = (
                f"{path} has format {header.get('format')!r}; this version reads "
                f"format {FORMAT} only. Rebuild it with scripts/build_history.py"
            )
            raise ValueError(msg)
        days = tuple(date.fromordinal(int(n)) for n in stored["days"])
        arrays = {name: np.asarray(stored[name], dtype=np.float64) for name in _ARRAYS}
    if (header["first"], header["last"]) != (days[0].isoformat(), days[-1].isoformat()):
        msg = (
            f"{path}: header says {header['first']}..{header['last']} but the stored days "
            f"run {days[0]}..{days[-1]}"
        )
        raise ValueError(msg)
    return MarketHistory(days=days, method=header["method"], source=header["source"], **arrays)


def bundled_history() -> MarketHistory:
    """Load the history shipped inside the package (``backtestlab/data/history.npz``).

    Raises
    ------
    FileNotFoundError
        If the file is absent; the message names the path and the command that builds it.

    References
    ----------
    .. [1] Python documentation, ``importlib.resources`` (reading package data).
    """
    resource = resources.files(_DATA_PACKAGE) / _DATA_DIR / _DATA_FILE
    with resources.as_file(resource) as path:
        if not path.is_file():
            msg = (
                f"the bundled history {path} does not exist; build it with "
                "`python scripts/build_history.py` (downloads the Treasury's yearly CSVs)"
            )
            raise FileNotFoundError(msg)
        return load_history(path)
