"""The JSON service: payloads in, library results out as strict camelCase JSON.

Expected values come from direct library calls (``luck_report``, ``run``, ``evaluate``,
``parse``) or from hand-built data, never from the service's own output.
"""

import json
import math
import time
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from backtestlab import (
    EXAMPLES,
    UNIVERSE,
    Attempts,
    BacktestSettings,
    MarketHistory,
    bundled_history,
    in_words,
    luck_report,
    parse,
    run,
    select,
)
from backtestlab.formula.evaluate import evaluate
from backtestlab.formula.language import FIELDS, OPERATORS
from backtestlab.formula.tree import to_text
from backtestlab.luck.report import LuckReport
from backtestlab.metrics import live_start
from backtestlab.service import ROUTES, ContinuityError, PayloadError, handle, top_up
from backtestlab.storage import load_history, save_history

SPLIT = date(2010, 1, 1)
CARRY_ROLL = next(e for e in EXAMPLES if e.id == "carry-roll")


@pytest.fixture(scope="module")
def market() -> MarketHistory:
    return bundled_history()


def strict(response: dict[str, object]) -> str:
    """Serialise as strict JSON: ``nan`` or ``inf`` anywhere raises ``ValueError``."""
    return json.dumps(response, allow_nan=False)


def keys_of(value: object) -> set[str]:
    """Every object key at any depth of a decoded JSON value."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in keys_of(v)}
    if isinstance(value, list):
        return {k for v in value for k in keys_of(v)}
    return set()


def run_payload(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "formula": CARRY_ROLL.formula,
        "tenors": list(CARRY_ROLL.tenors),
        "hedge": CARRY_ROLL.hedge,
        "costBp": 0.5,
        "delay": 1,
        "split": SPLIT.isoformat(),
        "attempts": {"count": 3, "sharpes": [0.4, -0.1, 0.2]},
    }
    payload.update(changes)
    return payload


def test_routes() -> None:
    assert ROUTES == ("language", "check", "run")


def test_unknown_route_is_a_payload_error(market: MarketHistory) -> None:
    with pytest.raises(PayloadError, match="'price'"):
        handle("price", {}, market)


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("payload", [None, ["formula"], "formula"])
def test_a_payload_that_is_not_an_object_is_a_payload_error(
    market: MarketHistory, route: str, payload: object
) -> None:
    with pytest.raises(PayloadError, match="must be a JSON object"):
        handle(route, cast("Mapping[str, object]", payload), market)


# -- check -------------------------------------------------------------------------------


def test_check_reads_back(market: MarketHistory) -> None:
    text = "-delta( yield ,20)"
    body = json.loads(strict(handle("check", {"formula": text}, market)))
    assert body["formula"] == "-delta(yield, 20)"
    assert body["words"] == in_words(parse(text))
    # "-delta( yield ,20)": the 2 of 20 is character 15, counted by hand.
    assert body["numbers"] == [{"ordinal": 0, "value": 20, "start": 15, "isWindow": True}]
    assert body["lastDay"] == market.days[-1].isoformat()
    assert "error" not in body


def test_check_numbers_tell_windows_from_constants(market: MarketHistory) -> None:
    body = json.loads(strict(handle("check", {"formula": "delta(yield, 5) * 2.5"}, market)))
    assert body["numbers"] == [
        {"ordinal": 0, "value": 5, "start": 13, "isWindow": True},
        {"ordinal": 1, "value": 2.5, "start": 18, "isWindow": False},
    ]


def test_check_error_points_at_the_character(market: MarketHistory) -> None:
    body = json.loads(strict(handle("check", {"formula": "-delta(yeild, 20)"}, market)))
    assert body["error"] == {
        "message": "unknown field `yeild`",
        "position": 7,
        "suggestion": "yield",
        "name": None,
    }
    assert body["lastDay"] == market.days[-1].isoformat()
    assert "formula" not in body


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("delta(yield, yield)", "delta"),  # a window that is not a plain number
        ("ts_mean(yield, 2.5)", "ts_mean"),  # a window that is not whole
        ("ts_std(yield, 3000)", "ts_std"),  # a window past 2520
        ("delta(yield)", "delta"),  # the wrong number of arguments
        ("rank", "rank"),  # a function written without arguments
        ("yield(5)", "yield"),  # a field written as a function
        ("foo(yield)", None),  # an unknown function
        ("yeild", None),  # an unknown field
        ("1 +", None),  # the formula ends too early
        ("abs(" * 51 + "1" + ")" * 51, None),  # too deep, though it points at `abs`
        ("", None),  # empty
    ],
)
def test_check_error_names_the_known_field_or_operator(
    market: MarketHistory, text: str, name: str | None
) -> None:
    body = json.loads(strict(handle("check", {"formula": text}, market)))
    assert body["error"]["name"] == name


def test_check_rejects_a_malformed_payload(market: MarketHistory) -> None:
    with pytest.raises(PayloadError, match=r"'formula'.*42"):
        handle("check", {"formula": 42}, market)
    with pytest.raises(PayloadError, match=r"'tenors'.*'10 Yr'"):
        handle("check", {"formula": "yield", "tenors": ["10 Yr"]}, market)
    with pytest.raises(PayloadError, match="'formula'"):
        handle("check", {}, market)


# -- run ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def direct(market: MarketHistory) -> LuckReport:
    """Return the library's own report for the carry-roll example, n = 1000 and seed 0."""
    settings = BacktestSettings(
        CARRY_ROLL.formula, CARRY_ROLL.tenors, CARRY_ROLL.hedge, 0.5, SPLIT, 1
    )
    return luck_report(market, settings, Attempts(3, (0.4, -0.1, 0.2)), 1000, 1000, 0)


@pytest.fixture(scope="module")
def served(market: MarketHistory) -> str:
    return strict(handle("run", run_payload(), market))


def test_run_matches_the_library(served: str, direct: LuckReport, market: MarketHistory) -> None:
    body = json.loads(served)
    assert set(body) == {
        "formula",
        "words",
        "lastDay",
        "split",
        "days",
        "pnl",
        "metrics",
        "bootstrap",
        "random",
        "deflated",
        "sensitivity",
        "verdict",
    }
    assert body["metrics"]["inSample"]["sharpe"] == direct.metrics.in_sample.sharpe
    assert body["metrics"]["outOfSample"]["sharpe"] == direct.metrics.out_of_sample.sharpe
    assert body["verdict"]["label"] == direct.verdict.label
    assert body["verdict"]["sentence"] == direct.verdict.sentence
    assert body["verdict"]["reasons"] == list(direct.verdict.reasons)
    assert body["deflated"]["trials"] == direct.deflated.trials == 4
    assert body["deflated"]["pValue"] == direct.deflated.p_value
    assert body["random"]["nShifts"] == direct.random.n_shifts == 1000
    assert body["random"]["shareOutOfSample"] == direct.random.share_out_of_sample
    assert body["bootstrap"]["full"]["nPaths"] == direct.bootstrap[2].n_paths == 1000
    assert body["bootstrap"]["inSample"]["sharpe"]["p50"] == direct.bootstrap[0].sharpe.p50
    assert direct.sensitivity.lines == ()  # the formula has no number to vary
    assert body["sensitivity"] == {"lines": []}
    assert body["formula"] == to_text(parse(CARRY_ROLL.formula))
    assert body["words"] == in_words(parse(CARRY_ROLL.formula))
    assert body["lastDay"] == market.days[-1].isoformat()
    assert body["split"] == "2010-01-01"


def test_run_days_and_pnl(served: str, direct: LuckReport) -> None:
    body = json.loads(served)
    result = direct.result
    assert body["days"] == [d.isoformat() for d in result.days]
    start = live_start(result.positions)
    assert start is not None
    assert start > 0
    assert body["pnl"][:start] == [None] * start  # warm-up days
    assert body["pnl"][-1] is None  # tomorrow is unknown
    live = [x if math.isfinite(x) else None for x in result.pnl[start:].tolist()]
    assert body["pnl"][start:] == live


def test_a_far_deadline_changes_nothing(served: str, market: MarketHistory) -> None:
    """With an hour to spare the answer is the same text, byte for byte, as with no limit."""
    limited = strict(handle("run", run_payload(), market, deadline=time.monotonic() + 3600.0))
    assert limited == served


def test_run_keys_are_camel_case(served: str) -> None:
    keys = keys_of(json.loads(served))
    assert not [k for k in keys if "_" in k]
    assert {"inSample", "outOfSample", "maxDrawdownDays", "pnlByYear", "bandDays"} <= keys


def _reject(market: MarketHistory, payload: dict[str, object], pattern: str) -> None:
    with pytest.raises(PayloadError, match=pattern):
        handle("run", payload, market)


@pytest.mark.parametrize(
    ("changes", "pattern"),
    [
        ({"seed": 7}, r"'seed'.*7"),
        ({"costBp": -1}, r"'costBp'.*-1"),
        ({"costBp": 11}, r"'costBp'.*11"),
        ({"costBp": "1"}, r"'costBp'.*'1'"),
        ({"costBp": 10**400}, r"'costBp'.*an integer of 1329 bits"),
        ({"delay": 2}, r"'delay'.*2"),
        ({"delay": True}, r"'delay'.*True"),
        ({"tenors": []}, r"'tenors'.*\[\]"),
        ({"tenors": ["10 Yr", "9 Yr"]}, r"'tenors'.*'9 Yr'"),
        ({"tenors": ["10 Yr", 10]}, r"'tenors\[1\]'.*10"),
        ({"tenors": "10 Yr"}, r"'tenors'.*'10 Yr'"),
        ({"tenors": ["10 Yr"], "hedge": "parallel"}, r"'hedge'.*'parallel'.*'10 Yr'"),
        ({"hedge": "sideways"}, r"'hedge'.*'sideways'"),
        ({"split": "2010-13-01"}, r"'split'.*'2010-13-01'"),
        ({"split": "20100101"}, r"'split'.*'20100101'"),
        ({"attempts": {"count": True, "sharpes": []}}, r"'attempts.count'.*True"),
        ({"attempts": {"count": 1, "sharpes": [0.1], "x": 1}}, r"'x'.*'attempts'"),
        ({"attempts": {"count": 1, "sharpes": [500.0]}}, r"'attempts'.*500"),
        ({"attempts": {"count": 1, "sharpes": [10**400]}}, r"'attempts.sharpes\[0\]'.*1329"),
        ({"attempts": [3]}, r"'attempts'.*\[3\]"),
        ({"formula": "-delta(yield, 20)" + " " * 484}, r"'formula'.*501 characters"),
        ({"formula": "-delta(yeild, 20)"}, r"'formula'.*yeild.*did you mean `yield`"),
    ],
)
def test_run_rejects(market: MarketHistory, changes: dict[str, object], pattern: str) -> None:
    _reject(market, run_payload(**changes), pattern)


def test_run_cuts_a_long_formula_error(market: MarketHistory) -> None:
    """A 10,000-character unknown name: the message stays short, the name cut."""
    with pytest.raises(PayloadError, match=r"'formula'.*does not parse") as caught:
        handle("run", run_payload(formula="y" * 10_000), market)
    assert len(str(caught.value)) < 200


@pytest.mark.parametrize(
    "changes",
    [{"costBp": 0}, {"costBp": 10}, {"delay": 0}],
)
def test_run_accepts_the_bounds(market: MarketHistory, changes: dict[str, object]) -> None:
    payload = run_payload(formula="-delta(yield, 250)", tenors=["10 Yr"], hedge="none")
    payload.update(changes)
    body = json.loads(strict(handle("run", payload, market)))
    assert body["lastDay"] == market.days[-1].isoformat()


def test_run_rejects_a_missing_key(market: MarketHistory) -> None:
    payload = run_payload()
    del payload["split"]
    _reject(market, payload, "'split'")


def test_run_drops_null_sharpes(market: MarketHistory) -> None:
    """A ``null`` Sharpe is a try whose Sharpe was undefined: it counts but has no value."""
    settings = BacktestSettings("-delta(yield, 250)", ("10 Yr",), "none", 0.0, SPLIT, 1)
    expected = luck_report(market, settings, Attempts(2, (0.3,)), 1000, 1000, 0)
    payload = run_payload(
        formula="-delta(yield, 250)",
        tenors=["10 Yr"],
        hedge="none",
        costBp=0,
        attempts={"count": 2, "sharpes": [None, 0.3]},
    )
    body = json.loads(strict(handle("run", payload, market)))
    assert body["deflated"]["trials"] == expected.deflated.trials == 3
    assert body["deflated"]["benchmark"] == expected.deflated.benchmark
    assert body["deflated"]["reason"] == expected.deflated.reason
    (line,) = expected.sensitivity.lines
    assert body["sensitivity"]["lines"] == [
        {
            "ordinal": 0,
            "base": 250,
            "isWindow": True,
            "values": list(line.values),
            "sharpes": [x if math.isfinite(x) else None for x in line.sharpes],
            "reason": line.reason,
        }
    ]


def test_json_is_strict(market: MarketHistory) -> None:
    """A book that is never live in sample: its nan statistics become ``null``."""
    payload = run_payload(formula="ts_mean(yield, 2520)", split="1995-01-01")
    response = handle("run", payload, market)
    body = json.loads(strict(response))
    assert body["metrics"]["inSample"]["sharpe"] is None
    assert body["deflated"]["sharpe"] is None


# -- language ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def language(market: MarketHistory) -> str:
    return strict(handle("language", {}, market))


def test_language_lists_every_name(language: str, market: MarketHistory) -> None:
    body = json.loads(language)
    assert set(body) == {
        "fields",
        "operators",
        "examples",
        "tutorial",
        "tenors",
        "limits",
        "lastDay",
        "worked",
    }
    assert [f["name"] for f in body["fields"]] == [f.name for f in FIELDS]
    assert [o["name"] for o in body["operators"]] == [o.name for o in OPERATORS]
    assert body["fields"][0] == {
        "name": FIELDS[0].name,
        "description": FIELDS[0].description,
        "example": FIELDS[0].example,
        "unit": FIELDS[0].unit,
        "lookback": FIELDS[0].lookback,
    }
    delta = next(o for o in body["operators"] if o["name"] == "delta")
    assert delta["args"] == ["series", "window"]
    assert delta["singular"] == "the change in {0} over the last day"
    assert [e["id"] for e in body["examples"]] == [e.id for e in EXAMPLES]
    butterfly = next(e for e in body["examples"] if e["id"] == "butterfly")
    assert butterfly["formula"] == "ts_zscore(curvature, 250) * if(maturity == 5, 2, -1)"
    assert butterfly["tenors"] == ["2 Yr", "5 Yr", "10 Yr"]
    assert body["tutorial"][-1] == {
        "id": "delay",
        "formula": "-delta(yield, 20)",
        "tenors": ["10 Yr"],
        "hedge": "none",
        "delay": 0,
    }
    assert body["tenors"] == [t.label for t in UNIVERSE]
    assert body["limits"] == {
        "characters": 500,
        "nodes": 200,
        "window": 2520,
        "bootstrap": 1000,
        "random": 1000,
    }
    assert body["lastDay"] == market.days[-1].isoformat()
    assert not [k for k in keys_of(body) if "_" in k]


def test_language_worked_example(language: str, market: MarketHistory) -> None:
    """Decision 8: the rows are the formula's values and ``run``'s positions on 2024-03-01."""
    worked = json.loads(language)["worked"]
    formula, tenors, day = "-delta(yield, 20)", ("2 Yr", "5 Yr", "10 Yr"), date(2024, 3, 1)
    assert {k: worked[k] for k in ("day", "formula", "tenors", "hedge")} == {
        "day": "2024-03-01",
        "formula": formula,
        "tenors": list(tenors),
        "hedge": "parallel",
    }
    i = market.days.index(day)
    values = evaluate(parse(formula), market, select(tenors))[i]
    # The position the day's formula sets is held over r(i + delay); delay is 1.
    sized = run(market, BacktestSettings(formula, tenors, "none", 0.0, day)).positions[i + 1]
    held = run(market, BacktestSettings(formula, tenors, "parallel", 0.0, day)).positions[i + 1]
    assert worked["rows"] == [
        {"tenor": t, "value": float(v), "sized": float(s), "held": float(h)}
        for t, v, s, h in zip(tenors, values, sized, held, strict=True)
    ]
    # And by hand: both books are $10,000 per bp gross; the sized one keeps the formula's
    # signs, the hedged one is DV01-neutral.
    rows = worked["rows"]
    assert sum(abs(r["sized"]) for r in rows) == pytest.approx(10_000.0)
    assert sum(abs(r["held"]) for r in rows) == pytest.approx(10_000.0)
    assert sum(r["held"] for r in rows) == pytest.approx(0.0, abs=1e-9)
    assert all(np.sign(r["sized"]) == np.sign(r["value"]) for r in rows)
    assert all(r["value"] != 0.0 for r in rows)


def test_language_takes_no_fields(market: MarketHistory) -> None:
    with pytest.raises(PayloadError, match=r"'formula'.*'yield'"):
        handle("language", {"formula": "yield"}, market)


# -- top_up ------------------------------------------------------------------------------

BONDS_TENORS = ["3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr"]
_ROWS = ("total", "carry_roll", "rates", "dv01")


def _first(history: MarketHistory, n: int, tmp_path: Path) -> MarketHistory:
    """Return the first ``n`` days of ``history``, last row ``nan``, through a file."""
    rows = {name: np.array(getattr(history, name)[:n]) for name in (*_ROWS, "yields")}
    funding = np.array(history.funding[:n])
    for name in _ROWS:
        rows[name][-1] = np.nan
    funding[-1] = np.nan
    cut = MarketHistory(
        days=history.days[:n],
        funding=funding,
        method=history.method,
        source=history.source,
        **rows,
    )
    path = tmp_path / "first.npz"
    save_history(cut, path)
    return load_history(path)


def _body(history: MarketHistory, rows: range) -> dict[str, object]:
    """Return a bonds ``/history.json`` body for the stored rows, percent yields copied."""
    yields: list[list[float | None]] = []
    for r in rows:
        stored = dict(zip((t.label for t in UNIVERSE), history.yields[r].tolist(), strict=True))
        row = [stored.get(label, 4.5) for label in BONDS_TENORS]  # 20 Yr, 30 Yr: any value
        yields.append([None if v is None or math.isnan(v) else v for v in row])
    return {
        "day": history.days[rows[-1]].isoformat(),
        "years": 1,
        "from": history.days[rows[0]].isoformat(),
        "tenors": BONDS_TENORS,
        "days": [history.days[r].isoformat() for r in rows],
        "yields": yields,
    }


def test_top_up(market: MarketHistory, tmp_path: Path) -> None:
    stored = _first(market, 300, tmp_path)
    extended = top_up(stored, _body(market, range(299, 303)))
    assert extended.days == market.days[:303]
    for name in ("total", "dv01"):
        got, want = getattr(extended, name), getattr(market, name)
        np.testing.assert_allclose(got[:302], want[:302], rtol=0, atol=1e-12, err_msg=name)
        assert np.isnan(got[302]).all(), name  # tomorrow is unknown by contract
    # A body reaching back past the stored last day uses only the newer days.
    overlapping = top_up(stored, _body(market, range(290, 303)))
    np.testing.assert_array_equal(overlapping.total, extended.total)
    # Nothing newer: the history comes back unchanged.
    assert top_up(stored, _body(market, range(280, 300))) is stored


def test_top_up_reads_a_null_as_absent(market: MarketHistory, tmp_path: Path) -> None:
    stored = _first(market, 300, tmp_path)
    body = _body(market, range(299, 302))
    rows = body["yields"]
    assert isinstance(rows, list)
    rows[2][BONDS_TENORS.index("7 Yr")] = None
    extended = top_up(stored, body)
    assert math.isnan(extended.yields[301, [t.label for t in UNIVERSE].index("7 Yr")])
    assert extended.yields[301, 0] == pytest.approx(market.yields[301, 0], abs=1e-12)


def test_top_up_rejects_a_body_that_starts_after_the_last_day(
    market: MarketHistory, tmp_path: Path
) -> None:
    stored = _first(market, 300, tmp_path)
    with pytest.raises(
        ContinuityError, match=rf"must include the stored last day {market.days[299]}"
    ):
        top_up(stored, _body(market, range(300, 303)))  # a hole: day 299 is not in the body
    with pytest.raises(PayloadError, match="must include the stored last day"):
        top_up(stored, _body(market, range(310, 315)))
    with pytest.raises(PayloadError, match="must include the stored last day"):
        top_up(stored, {**_body(market, range(299, 300)), "days": [], "yields": []})


def test_top_up_rejects_an_overlap_day_that_differs(market: MarketHistory, tmp_path: Path) -> None:
    stored = _first(market, 300, tmp_path)
    column = BONDS_TENORS.index("5 Yr")
    body = _body(market, range(299, 303))
    rows = body["yields"]
    assert isinstance(rows, list)
    rows[0][column] += 0.01  # one basis point (percent units)
    with pytest.raises(ContinuityError, match=rf"{market.days[299]}.*'5 Yr'"):
        top_up(stored, body)
    rows[0][column] = None  # a null where a value is stored is a mismatch too
    with pytest.raises(PayloadError, match=r"'5 Yr'.*received null"):
        top_up(stored, body)


def test_top_up_ignores_a_tenor_not_stored_on_the_overlap_day(
    market: MarketHistory, tmp_path: Path
) -> None:
    stored = _first(market, 300, tmp_path)
    body = _body(market, range(299, 303))
    rows = body["yields"]
    assert isinstance(rows, list)
    rows[0][BONDS_TENORS.index("20 Yr")] = 99.0  # not in the universe
    assert top_up(stored, body).days == market.days[:303]


def _malformed(body: dict[str, object], **changes: object) -> dict[str, object]:
    return {**body, **changes}


@pytest.mark.parametrize(
    ("changes", "pattern"),
    [
        ({"days": None}, r"'days'.*None"),
        ({"tenors": "3 Mo"}, r"'tenors'.*'3 Mo'"),
        ({"tenors": [t for t in BONDS_TENORS if t != "5 Yr"]}, r"'tenors'.*'5 Yr'"),
        ({"tenors": [*BONDS_TENORS[:-1], "2 Yr"]}, r"'tenors'.*repeated \['2 Yr'\]"),
        ({"tenors": [*BONDS_TENORS[:-1], 30]}, r"'tenors\[9\]'.*30"),
        ({"days": ["2026-12-11", "not a day", "2026-12-16"]}, r"'days\[1\]'.*'not a day'"),
        ({"yields": [[1.0] * 3] * 3}, r"'yields\[0\]'.*3"),
        ({"yields": [[1.0] * 10] * 2}, r"'yields'.*2.*'days'.*3"),
        ({"yields": [["4.1"] * 10] * 3}, r"'yields\[0\]\[0\]'.*'4.1'"),
        ({"yields": [[math.inf] * 10] * 3}, r"'yields\[0\]\[0\]'.*inf"),
        ({"yields": [[10**400] * 10] * 3}, r"'yields\[0\]\[0\]'.*1329 bits"),
        ({"days": ["2026-12-11", "2026-12-16", "2026-12-15"]}, r"'days'.*2026-12-15"),
    ],
)
def test_top_up_rejects_a_malformed_body(
    market: MarketHistory, changes: dict[str, object], pattern: str
) -> None:
    end = len(market.days)
    base = _body(market, range(end - 2, end))
    rows = base["yields"]
    assert isinstance(rows, list)
    body = {
        **base,
        "yields": [rows[-1]] * 3,
        "days": [market.days[-1].isoformat(), "2026-12-14", "2026-12-15"],
    }
    with pytest.raises(PayloadError, match=pattern):
        top_up(market, _malformed(body, **changes))


@pytest.mark.parametrize("body", [None, [], ["tenors", "days", "yields"], [1, "a"], "days"])
def test_top_up_rejects_a_body_that_is_not_an_object(market: MarketHistory, body: object) -> None:
    with pytest.raises(PayloadError, match="must be a JSON object"):
        top_up(market, cast("Mapping[str, object]", body))


def test_top_up_rejects_a_body_without_days(market: MarketHistory) -> None:
    with pytest.raises(PayloadError, match="'days'"):
        top_up(market, {"tenors": BONDS_TENORS, "yields": []})
