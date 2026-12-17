"""The JSON service the website's API calls: routes ``language``, ``check`` and ``run``.

``handle(route, payload, market)`` turns a decoded JSON payload into the library's own
objects (``BacktestSettings``, ``Attempts``), calls the library, and turns its results back
into JSON. ``top_up`` turns the bonds site's ``/history.json`` body into Treasury days and
extends a history with them.

This module **computes nothing**. Every number it returns comes from a library call
(``parse``, ``evaluate``, ``run``, ``luck_report``); the work here is checking the payload
and translating, as in ``bondlab.ui.service``. A formula here would be a second
implementation with no tests behind it.

Responses are strict JSON: ``nan`` and ``inf`` become ``null``, dates become ISO strings
(``YYYY-MM-DD``), keys are camelCase, and a library dataclass becomes an object of its
fields, nested as they are. A malformed payload raises :class:`PayloadError`, whose
message names the key and the value; a formula that does not parse is an answer of
``check`` (``{"error": ...}``) but a ``PayloadError`` of ``run``.

The visitor sets neither the compute size nor the seed: ``run`` always draws
``N_BOOTSTRAP`` bootstrap paths and ``N_RANDOM`` random strategies from ``SEED``. The
caller may give ``handle`` a ``deadline`` (a ``time.monotonic()`` instant); a ``run`` that
passes it stops within about one operator's time and raises :class:`RunTimeout`, which is
not a ``PayloadError``: the payload was fine, the run was too long.

References
----------
.. [1] T. Bray (ed.), *The JavaScript Object Notation (JSON) Data Interchange Format*,
   RFC 8259, 2017: no ``NaN`` or ``Infinity`` among the values, hence ``null``.
.. [2] ISO 8601-1:2019, *Date and time*: the calendar date ``YYYY-MM-DD``.
"""

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import fields, is_dataclass
from datetime import date
from typing import Literal, TypeAlias, get_args

import numpy as np
from bondlab.data.treasury import Tenor, TreasuryDay

from backtestlab.backtest import BacktestSettings, run
from backtestlab.deadline import RunTimeout
from backtestlab.formula.evaluate import evaluate
from backtestlab.formula.language import FIELDS, OPERATORS
from backtestlab.formula.parser import MAX_CHARACTERS, MAX_NODES, MAX_WINDOW, FormulaError, parse
from backtestlab.formula.tree import Node, numbers, to_text, window_ordinals
from backtestlab.formula.words import in_words
from backtestlab.guide import EXAMPLES, TUTORIAL
from backtestlab.hedge import _MIN_MATURITIES, HedgeMode
from backtestlab.luck.bootstrap import MAX_PATHS
from backtestlab.luck.deflated import Attempts
from backtestlab.luck.report import luck_report
from backtestlab.luck.shifts import MAX_SHIFTS
from backtestlab.market import MarketHistory, extend_history
from backtestlab.metrics import live_start
from backtestlab.universe import UNIVERSE, select

__all__ = [
    "N_BOOTSTRAP",
    "N_RANDOM",
    "ROUTES",
    "SEED",
    "PayloadError",
    "RunTimeout",
    "handle",
    "top_up",
]

Json: TypeAlias = bool | int | float | str | list["Json"] | dict[str, "Json"] | None

N_BOOTSTRAP = MAX_PATHS
"""Bootstrap paths per run: the library's limit, 1,000 (plan Decision 2)."""
N_RANDOM = MAX_SHIFTS
"""Random strategies per run: the library's limit, 1,000 (plan Decision 2)."""
SEED = 0
"""The seed of every run (plan Decision 2): the same settings give the same report."""

WORKED_DAY = date(2024, 3, 1)
WORKED_FORMULA = "-delta(yield, 20)"
WORKED_TENORS = ("2 Yr", "5 Yr", "10 Yr")
WORKED_HEDGE: HedgeMode = "parallel"

COST_BP_MAX = 10.0
"""The highest cost, in bp of yield, a run accepts. The lab's slider runs 0 to 5; the API
accepts up to 10, so a request may go further than the slider but not without limit."""

_LABELS = tuple(t.label for t in UNIVERSE)
_HEDGES: tuple[HedgeMode, ...] = get_args(HedgeMode)
_DELAYS: dict[int, Literal[0, 1]] = {0: 0, 1: 1}
_PERCENT = 100.0
_OVERLAP_TOLERANCE = 1e-9
_ISO_DAY = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)
_SHOWN = 60  # characters of a rejected value shown in a message
_HUGE = 10**18  # an integer beyond this is shown by its size, not its digits
_NAMES = frozenset(f.name for f in FIELDS) | frozenset(o.name for o in OPERATORS)
# The parser's errors that are about one known field or operator, read from its messages
# (backtestlab.formula.parser): a function written without arguments, a field written as a
# function, the wrong number of arguments, and a bad window. Unknown names, syntax and the
# size limits name nothing.
_NAMED_ERRORS = (
    re.compile(r"`(?P<name>\w+)` is a function; "),
    re.compile(r"`(?P<name>\w+)` is a field, not a function"),
    re.compile(r"`(?P<name>\w+)` takes [0-9]+ argument"),
    re.compile(r"the window of `(?P<name>\w+)` must be "),
)


class PayloadError(ValueError):
    """A malformed request payload or history body; the message names the key and value."""


# -- reading the payload -----------------------------------------------------------------


def _cut(text: str) -> str:
    """Return ``text`` cut to 60 characters, for an error message."""
    return text if len(text) <= _SHOWN else f"{text[: _SHOWN - 3]}..."


def _shown(value: object) -> str:
    """Return ``repr(value)``, cut to 60 characters; a huge integer is described by its size."""
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > _HUGE:
        return f"an integer of {value.bit_length()} bits"
    return _cut(repr(value))


def _keys(payload: Mapping[str, object], expected: tuple[str, ...], where: str) -> None:
    """Raise unless ``payload`` has exactly the keys ``expected``, naming the odd one."""
    for key, value in payload.items():
        if key not in expected:
            msg = (
                f"unknown field {key!r} (value {_shown(value)}) in {where}; "
                f"it takes {list(expected) or 'no fields'}"
            )
            raise PayloadError(msg)
    for key in expected:
        if key not in payload:
            msg = f"missing field {key!r} in {where}; received {sorted(payload)}"
            raise PayloadError(msg)


def _string(value: object, name: str) -> str:
    if not isinstance(value, str):
        msg = f"field {name!r} must be a string; received {_shown(value)}"
        raise PayloadError(msg)
    return value


def _list(value: object, name: str) -> list[object]:
    if not isinstance(value, list):
        msg = f"field {name!r} must be an array; received {_shown(value)}"
        raise PayloadError(msg)
    return value


def _mapping(value: object, name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        msg = f"field {name!r} must be an object; received {_shown(value)}"
        raise PayloadError(msg)
    return {str(k): v for k, v in value.items()}


def _number(value: object, name: str) -> float:
    """Return a JSON number (not a bool) that is finite, as a float."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"field {name!r} must be a number; received {_shown(value)}"
        raise PayloadError(msg)
    try:
        number = float(value)  # an int past the float range raises OverflowError here
    except OverflowError:
        number = math.inf
    if not math.isfinite(number):
        msg = f"field {name!r} must be a finite number; received {_shown(value)}"
        raise PayloadError(msg)
    return number


def _iso_day(value: object, name: str) -> date:
    """Return the day of a ``YYYY-MM-DD`` string that is a real calendar day."""
    text = _string(value, name)
    try:
        if _ISO_DAY.fullmatch(text) is None:
            raise ValueError(text)  # noqa: TRY301 (one message for both failures)
        return date.fromisoformat(text)
    except ValueError as error:
        msg = f"field {name!r} must be a date written YYYY-MM-DD; received {_shown(value)}"
        raise PayloadError(msg) from error


# -- writing the response ----------------------------------------------------------------


def _camel(name: str) -> str:
    """``share_out_of_sample`` to ``shareOutOfSample``."""
    head, *rest = name.split("_")
    return head + "".join(part[:1].upper() + part[1:] for part in rest)


def _json(value: object) -> Json:
    """Translate a library value to strict JSON: no number is changed, only its form.

    ``nan`` and ``inf`` become ``None``; dates ISO strings; tuples, lists and arrays lists;
    a dataclass an object of its fields with camelCase keys.
    """
    if isinstance(value, np.ndarray):
        return [_json(item) for item in value.tolist()]
    if isinstance(value, tuple | list):
        return [_json(item) for item in value]
    if is_dataclass(value) and not isinstance(value, type):
        return {_camel(f.name): _json(getattr(value, f.name)) for f in fields(value)}
    return _scalar(value)


def _scalar(value: object) -> Json:
    """Translate one number, string, date or ``None``; see :func:`_json`."""
    if isinstance(value, np.generic):
        value = value.item()  # a numpy bool, integer or float as the Python one
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, date):
        return value.isoformat()
    if value is None or isinstance(value, bool | str | int):
        return value
    msg = f"no JSON form for {type(value).__name__} {_shown(value)}"
    raise TypeError(msg)


def _last_day(market: MarketHistory) -> str:
    return market.days[-1].isoformat()


# -- routes ------------------------------------------------------------------------------


def handle(
    route: str,
    payload: Mapping[str, object],
    market: MarketHistory,
    *,
    deadline: float | None = None,
) -> dict[str, object]:
    """Answer one API route with strict JSON; every number is the library's.

    ``language`` takes ``{}``; ``check`` takes ``{formula}``; ``run`` takes ``{formula,
    tenors, hedge, costBp, delay, split, attempts: {count, sharpes}}``. Every response
    carries ``lastDay``, the market's last stored day. See the module docstring for the
    JSON form, and the README's "Service" section for each response's keys.

    ``deadline`` is an optional ``time.monotonic()`` instant that bounds a ``run``: it is
    handed to ``luck_report`` (:mod:`backtestlab.deadline`). ``language`` and ``check`` do
    a fixed, small amount of work and do not read it. ``None`` checks nothing and the
    answer is unchanged.

    Raises
    ------
    PayloadError
        For an unknown route, a payload that is not an object, or one with a missing or
        unknown key, a wrong type or a value out of range; the message names the key and
        the value.
    RunTimeout
        If a ``run`` passes ``deadline``; nothing partial is returned.

    References
    ----------
    .. [1] RFC 8259 (strict JSON: ``null`` for a number that is not finite).
    """
    handler = _HANDLERS.get(route)
    if handler is None:
        msg = f"unknown route {_shown(route)}; the routes are {list(ROUTES)}"
        raise PayloadError(msg)
    payload_object: object = payload  # the annotation is not enforced at run time
    if not isinstance(payload_object, Mapping):
        msg = f"the {route} payload must be a JSON object; received {_shown(payload_object)}"
        raise PayloadError(msg)
    return handler(payload, market, deadline)


def _language(
    payload: Mapping[str, object], market: MarketHistory, _deadline: float | None
) -> dict[str, object]:
    """Answer ``language``: the vocabulary, the guide's examples, the limits, the worked day."""
    _keys(payload, (), "the language request")
    return {
        "fields": _json(FIELDS),
        "operators": _json(OPERATORS),
        "examples": _json(EXAMPLES),
        "tutorial": _json(TUTORIAL),
        "tenors": list(_LABELS),
        "limits": {
            "characters": MAX_CHARACTERS,
            "nodes": MAX_NODES,
            "window": MAX_WINDOW,
            "bootstrap": MAX_PATHS,
            "random": MAX_SHIFTS,
        },
        "lastDay": _last_day(market),
        "worked": _worked(market),
    }


def _worked(market: MarketHistory) -> dict[str, object]:
    """Decision 8: on ``WORKED_DAY``, each tenor's formula value and the positions it sets.

    ``value`` is ``evaluate``'s value on that day; ``sized`` and ``held`` are ``run``'s
    positions from that day's reading, unhedged and hedged: the row ``delay`` (1) days
    later, since the position read on day *t* is held over r(t + delay).
    """
    if WORKED_DAY not in market.days:
        msg = f"the worked example's day {WORKED_DAY} is not a stored day of this history"
        raise ValueError(msg)
    day = market.days.index(WORKED_DAY)
    values = evaluate(parse(WORKED_FORMULA), market, select(WORKED_TENORS))[day]
    unhedged = BacktestSettings(WORKED_FORMULA, WORKED_TENORS, "none", 0.0, WORKED_DAY)
    hedged = BacktestSettings(WORKED_FORMULA, WORKED_TENORS, WORKED_HEDGE, 0.0, WORKED_DAY)
    sized = run(market, unhedged).positions[day + unhedged.delay]
    held = run(market, hedged).positions[day + hedged.delay]
    return {
        "day": WORKED_DAY.isoformat(),
        "formula": WORKED_FORMULA,
        "tenors": list(WORKED_TENORS),
        "hedge": WORKED_HEDGE,
        "rows": [
            {"tenor": label, "value": _json(v), "sized": _json(s), "held": _json(h)}
            for label, v, s, h in zip(WORKED_TENORS, values, sized, held, strict=True)
        ],
    }


def _error_name(error: FormulaError) -> str | None:
    """Return the known field or operator a parse error is about, or ``None``."""
    for pattern in _NAMED_ERRORS:
        match = pattern.match(error.message)
        if match is not None and match["name"] in _NAMES:
            return match["name"]
    return None


def _check(
    payload: Mapping[str, object], market: MarketHistory, _deadline: float | None
) -> dict[str, object]:
    """Answer ``check``: the formula read back, or where and why it does not parse."""
    _keys(payload, ("formula",), "the check request")
    text = _string(payload["formula"], "formula")
    try:
        tree = parse(text)
    except FormulaError as error:
        return {
            "error": {
                "message": error.message,
                "position": error.position,
                "suggestion": error.suggestion,
                "name": _error_name(error),
            },
            "lastDay": _last_day(market),
        }
    windows = window_ordinals(tree)
    return {
        "formula": to_text(tree),
        "words": in_words(tree),
        "numbers": [
            {
                "ordinal": n.ordinal,
                "value": _json(n.value),
                "start": n.start,
                "isWindow": n.ordinal in windows,
            }
            for n in numbers(tree)
        ],
        "lastDay": _last_day(market),
    }


_RUN_KEYS = ("formula", "tenors", "hedge", "costBp", "delay", "split", "attempts")


def _formula(value: object) -> tuple[str, Node]:
    text = _string(value, "formula")
    try:
        return text, parse(text)
    except FormulaError as error:
        msg = f"field 'formula' {_shown(text)} does not parse: {_cut(str(error))}"
        raise PayloadError(msg) from error


def _tenors(value: object) -> tuple[str, ...]:
    items = _list(value, "tenors")
    labels = tuple(_string(item, f"tenors[{k}]") for k, item in enumerate(items))
    try:
        select(labels)
    except ValueError as error:
        msg = f"field 'tenors' {_shown(items)} is not a selection: {error}"
        raise PayloadError(msg) from error
    return labels


def _hedge(value: object, tenors: tuple[str, ...]) -> HedgeMode:
    text = _string(value, "hedge")
    for mode in _HEDGES:
        if text == mode:
            needed = _MIN_MATURITIES.get(mode, 0)  # the library's own rule (hedge.py)
            if len(tenors) < needed:
                msg = (
                    f"field 'hedge' {mode!r} needs at least {needed} tenors; 'tenors' "
                    f"selects {len(tenors)}: {list(tenors)}"
                )
                raise PayloadError(msg)
            return mode
    msg = f"field 'hedge' must be one of {list(_HEDGES)}; received {_shown(value)}"
    raise PayloadError(msg)


def _cost_bp(value: object) -> float:
    cost = _number(value, "costBp")
    if not 0.0 <= cost <= COST_BP_MAX:
        msg = f"field 'costBp' must be from 0 to {COST_BP_MAX:g}; received {_shown(value)}"
        raise PayloadError(msg)
    return cost


def _delay(value: object) -> Literal[0, 1]:
    if type(value) is int and value in _DELAYS:
        return _DELAYS[value]
    msg = f"field 'delay' must be the integer 0 or 1; received {_shown(value)}"
    raise PayloadError(msg)


def _attempts(value: object) -> Attempts:
    """``{count, sharpes}``; a ``null`` Sharpe (an undefined one) is dropped, not counted."""
    parts = _mapping(value, "attempts")
    _keys(parts, ("count", "sharpes"), "field 'attempts'")
    count = parts["count"]
    if isinstance(count, bool) or not isinstance(count, int):
        msg = f"field 'attempts.count' must be an integer; received {_shown(count)}"
        raise PayloadError(msg)
    sharpes = tuple(
        _number(s, f"attempts.sharpes[{k}]")
        for k, s in enumerate(_list(parts["sharpes"], "attempts.sharpes"))
        if s is not None
    )
    try:
        return Attempts(count, sharpes)  # it checks the count's range and each Sharpe's
    except ValueError as error:
        msg = f"field 'attempts' {_shown(value)} is not valid: {error}"
        raise PayloadError(msg) from error


def _run(
    payload: Mapping[str, object], market: MarketHistory, deadline: float | None
) -> dict[str, object]:
    """``luck_report`` for the settings, at ``N_BOOTSTRAP``, ``N_RANDOM`` and ``SEED``."""
    _keys(payload, _RUN_KEYS, "the run request")
    text, tree = _formula(payload["formula"])
    tenors = _tenors(payload["tenors"])
    hedge = _hedge(payload["hedge"], tenors)
    settings = BacktestSettings(
        formula=text,
        tenors=tenors,
        hedge=hedge,
        cost_bp=_cost_bp(payload["costBp"]),
        split=_iso_day(payload["split"], "split"),
        delay=_delay(payload["delay"]),
    )
    attempts = _attempts(payload["attempts"])
    report = luck_report(market, settings, attempts, N_BOOTSTRAP, N_RANDOM, SEED, deadline=deadline)
    result = report.result
    start = live_start(result.positions)
    first_live = len(result.days) if start is None else start
    pnl = [None if i < first_live else _json(x) for i, x in enumerate(result.pnl.tolist())]
    return {
        "formula": to_text(tree),
        "words": in_words(tree),
        "lastDay": _last_day(market),
        "split": settings.split.isoformat(),
        "days": [d.isoformat() for d in result.days],
        "pnl": pnl,
        "metrics": _json(report.metrics),
        "bootstrap": {
            "inSample": _json(report.bootstrap[0]),
            "outOfSample": _json(report.bootstrap[1]),
            "full": _json(report.bootstrap[2]),
        },
        "random": _json(report.random),
        "deflated": _json(report.deflated),
        "sensitivity": _json(report.sensitivity),
        "verdict": _json(report.verdict),
    }


_Handler: TypeAlias = Callable[
    [Mapping[str, object], MarketHistory, float | None], dict[str, object]
]
_HANDLERS: dict[str, _Handler] = {
    "language": _language,
    "check": _check,
    "run": _run,
}

ROUTES = tuple(_HANDLERS)
"""The routes ``handle`` answers: ``("language", "check", "run")``."""


# -- the history top-up ------------------------------------------------------------------


def top_up(market: MarketHistory, body: Mapping[str, object]) -> MarketHistory:
    """Extend ``market`` with the days of a bonds ``/history.json`` body after its last day.

    The body is ``{tenors: [label, ...], days: ["YYYY-MM-DD", ...], yields: [[percent |
    null, ...], ...]}`` (other keys, such as ``day``, ``years`` and ``from``, are ignored),
    one ``yields`` row per day and one entry per tenor. Only the universe's eight tenors
    are read; each day after ``market.days[-1]`` becomes a ``TreasuryDay`` of decimal
    yields (percent / 100, a ``null`` tenor absent), and the result is
    ``extend_history(market, those days)``. The body must contain the stored last day, and
    that day's yields must equal the stored ones to 1e-9 in decimal for every universe
    tenor the history stores on it (a ``null`` where one is stored is a mismatch): that is
    what shows the new days follow on without a hole, with no holiday calendar. Days on or
    before the last stored day are then skipped; with none after it, ``market`` itself is
    returned.

    Raises
    ------
    PayloadError
        If the body is malformed: not an object, a missing key, a universe tenor missing from or
        repeated in ``tenors``, a day that is not ``YYYY-MM-DD``, a row of the wrong length, a yield
        that is not a finite number or ``null``, or newer days out of order; or if the body does
        not contain the stored last day, or its yields for that day differ from the stored ones.
        The message names the key and the value, or the day and the tenor.

    References
    ----------
    .. [1] U.S. Department of the Treasury, *Daily Treasury Par Yield Curve Rates*
       (yields published in percent).
    """
    body_object: object = body  # the annotation is not enforced at run time
    if not isinstance(body_object, Mapping):
        msg = f"the history body must be a JSON object; received {_shown(body_object)}"
        raise PayloadError(msg)
    for key in ("tenors", "days", "yields"):
        if key not in body:
            msg = f"missing field {key!r} in the history body; received {sorted(map(str, body))}"
            raise PayloadError(msg)
    tenors = _list(body["tenors"], "tenors")
    labels = [_string(t, f"tenors[{k}]") for k, t in enumerate(tenors)]
    missing = [label for label in _LABELS if label not in labels]
    repeated = [label for label in _LABELS if labels.count(label) > 1]
    if missing or repeated:
        msg = (
            f"field 'tenors' {_shown(labels)} must list each universe tenor once; "
            f"missing {missing}, repeated {repeated}"
        )
        raise PayloadError(msg)
    columns: dict[Tenor, int] = {t: labels.index(t.label) for t in UNIVERSE}
    days = _list(body["days"], "days")
    rows = _list(body["yields"], "yields")
    if len(rows) != len(days):
        msg = f"field 'yields' has {len(rows)} rows but field 'days' has {len(days)} days"
        raise PayloadError(msg)
    newer, overlap = _read_days(market.days[-1], days, rows, labels, columns)
    _require_overlap(market, overlap, days)
    try:
        return extend_history(market, newer)
    except ValueError as error:
        msg = f"field 'days' cannot extend the history: {error}"
        raise PayloadError(msg) from error


def _read_days(
    last: date,
    days: Sequence[object],
    rows: Sequence[object],
    labels: Sequence[str],
    columns: Mapping[Tenor, int],
) -> tuple[list[TreasuryDay], dict[Tenor, float] | None]:
    """Return the days after ``last`` and the yields of ``last`` itself (``None`` if absent)."""
    newer: list[TreasuryDay] = []
    overlap: dict[Tenor, float] | None = None
    for i, (text, raw) in enumerate(zip(days, rows, strict=True)):
        day = _iso_day(text, f"days[{i}]")
        row = _list(raw, f"yields[{i}]")
        if len(row) != len(labels):
            msg = f"field 'yields[{i}]' has {len(row)} values but field 'tenors' has {len(labels)}"
            raise PayloadError(msg)
        yields = _decimals(row, columns, i)
        if day > last:
            newer.append(TreasuryDay(day=day, yields=yields))
        elif day == last:
            overlap = yields
    return newer, overlap


def _require_overlap(
    market: MarketHistory, overlap: Mapping[Tenor, float] | None, days: Sequence[object]
) -> None:
    """Raise unless the body's row for the stored last day matches the stored yields to 1e-9."""
    last = market.days[-1]
    if overlap is None:
        shown = f"{days[0]}..{days[-1]}" if days else "no days"
        msg = (
            f"field 'days' ({shown}) must include the stored last day {last}, "
            "so the new days follow on without a gap"
        )
        raise PayloadError(msg)
    for column, tenor in enumerate(UNIVERSE):
        stored = float(market.yields[-1, column])
        if math.isnan(stored):
            continue
        got = overlap.get(tenor)
        if got is None or abs(got - stored / _PERCENT) > _OVERLAP_TOLERANCE:
            shown_got = "null" if got is None else f"{got * _PERCENT:g}"
            msg = (
                f"field 'yields' differs from the stored history on {last} "
                f"at tenor {tenor.label!r}: "
                f"stored {stored:g}, received {shown_got}"
            )
            raise PayloadError(msg)


def _decimals(row: Sequence[object], columns: Mapping[Tenor, int], i: int) -> dict[Tenor, float]:
    """Return the universe yields of one row as decimals; a ``null`` is absent."""
    yields: dict[Tenor, float] = {}
    for tenor, column in columns.items():
        value = row[column]
        if value is not None:
            yields[tenor] = _number(value, f"yields[{i}][{column}]") / _PERCENT
    return yields
