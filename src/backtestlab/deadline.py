"""A run's time limit: a ``time.monotonic()`` instant after which the work stops.

A caller that must answer in time (the website's API) passes a deadline to ``run``,
``luck_report`` or ``service.handle``. The work checks it between steps: before every
formula node is evaluated, before each chunk of bootstrap paths, before each random
strategy and before each sensitivity variant. Past the deadline it raises
:class:`RunTimeout`, so a run stops within about one step (one operator) of its limit and
returns nothing partial. ``None``, the default everywhere, means no limit: nothing is
checked and every number is unchanged.

References
----------
.. [1] Python Software Foundation, *The Python Standard Library*, ``time.monotonic``: a
   clock that cannot go backwards, so a deadline on it is not moved by a clock change.
"""

from time import monotonic

__all__ = ["RunTimeout", "check_deadline"]


class RunTimeout(Exception):  # noqa: N818 (the name the API and the spec use)
    """The run passed its deadline and was stopped between two steps.

    Not a ``ValueError``: the request was valid, it only took too long, so a caller that
    maps ``ValueError`` to a bad request does not mistake this for one.
    """


def check_deadline(deadline: float | None) -> None:
    """Raise :class:`RunTimeout` if ``deadline`` (a ``time.monotonic()`` value) has passed.

    With ``deadline`` ``None`` this does nothing.

    Raises
    ------
    RunTimeout
        If ``time.monotonic() > deadline``; the message says by how much.

    References
    ----------
    .. [1] Python Standard Library, ``time.monotonic``.
    """
    if deadline is None:
        return
    now = monotonic()
    if now > deadline:
        msg = f"the run passed its time limit by {now - deadline:.2f} s and was stopped"
        raise RunTimeout(msg)
