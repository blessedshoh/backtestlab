"""The guide's examples and tutorial steps: each runs, reads back in words, and fits its hedge."""

import math
from datetime import date

import numpy as np
import pytest

from backtestlab import (
    EXAMPLES,
    TUTORIAL,
    BacktestSettings,
    bundled_history,
    in_words,
    metrics,
    parse,
    run,
)
from backtestlab.formula.language import FIELDS, OPERATORS

SPLIT = date(2010, 1, 1)
COST_BP = 0.5
THREE = ("2 Yr", "5 Yr", "10 Yr")

SENTENCES = {
    "trend-10y": "minus the change in the yield over the last 60 days",
    "carry-roll": "the rank of (the carry plus the roll-down) across maturities, from 0 to 1",
    "curve-2s10s": (
        "(1 where the maturity is greater than 5, otherwise minus 1) times "
        "((the 10-year yield minus the 2-year yield) measured in standard deviations "
        "from its 250-day average)"
    ),
    "butterfly": (
        "(the curvature factor measured in standard deviations from its 250-day average) "
        "times (2 where the maturity equals 5, otherwise minus 1)"
    ),
}

LOOKBACKS = {
    "yield": "none",
    "carry": "none",
    "maturity": "none",
    "y3m": "none",
    "y2": "none",
    "y5": "none",
    "y10": "none",
    "rolldown": "none",
    "returns": "1 day",
    "level": "250 days (the factor fit)",
    "slope": "250 days (the factor fit)",
    "curvature": "250 days (the factor fit)",
}


def test_every_example_and_step_runs() -> None:
    market = bundled_history()
    cases = [
        (e.id, BacktestSettings(e.formula, e.tenors, e.hedge, COST_BP, SPLIT)) for e in EXAMPLES
    ]
    cases += [
        (s.id, BacktestSettings(s.formula, s.tenors, s.hedge, COST_BP, SPLIT, s.delay))
        for s in TUTORIAL
    ]
    assert len(cases) == 4 + 7
    for name, settings in cases:
        result = run(market, settings)
        sharpe = metrics(result, None, None).sharpe
        assert math.isfinite(sharpe), f"{name}: Sharpe is {sharpe}"
        held = result.positions[np.isfinite(result.positions)]
        assert np.any(held != 0.0), f"{name} never holds a position"


@pytest.mark.parametrize("example", [f.example for f in FIELDS] + [o.example for o in OPERATORS])
def test_every_reference_example_runs(example: str) -> None:
    settings = BacktestSettings(
        formula=example, tenors=THREE, hedge="none", cost_bp=COST_BP, split=SPLIT
    )
    result = run(bundled_history(), settings)
    assert result.positions.shape[1] == 3
    assert math.isfinite(metrics(result, None, None).sharpe), example


def test_examples_read_back_in_words() -> None:
    assert {e.id for e in EXAMPLES} == set(SENTENCES)
    for example in EXAMPLES:
        assert in_words(parse(example.formula)) == SENTENCES[example.id], example.id


def test_ids_are_unique_and_tenors_support_the_hedge() -> None:
    ids = [e.id for e in EXAMPLES] + [s.id for s in TUTORIAL]
    assert len(ids) == len(set(ids))
    needed = {"none": 1, "parallel": 2, "parallel_slope": 3}
    shapes = [(e.id, e.tenors, e.hedge) for e in EXAMPLES]
    shapes += [(s.id, s.tenors, s.hedge) for s in TUTORIAL]
    for name, tenors, hedge in shapes:
        assert len(tenors) >= needed[hedge], name


def test_values_follow_the_plan() -> None:
    by_id = {e.id: e for e in EXAMPLES}
    assert tuple(by_id) == ("trend-10y", "carry-roll", "curve-2s10s", "butterfly")
    assert by_id["trend-10y"].formula == "-delta(yield, 60)"
    assert by_id["trend-10y"].tenors == ("10 Yr",)
    assert by_id["curve-2s10s"].tenors == ("2 Yr", "10 Yr")
    assert by_id["butterfly"].hedge == "parallel_slope"
    # Ruling R4: curvature loads positively on the 5-year, so the belly's sign is flipped.
    assert by_id["butterfly"].formula == "ts_zscore(curvature, 250) * if(maturity == 5, 2, -1)"
    assert tuple(s.id for s in TUTORIAL) == (
        "long",
        "short",
        "trend",
        "revert",
        "compare",
        "hedge",
        "delay",
    )
    assert {s.id: s.delay for s in TUTORIAL} == {
        "long": 1,
        "short": 1,
        "trend": 1,
        "revert": 1,
        "compare": 1,
        "hedge": 1,
        "delay": 0,
    }
    assert [s.formula for s in TUTORIAL][:4] == [
        "1",
        "-1",
        "-delta(yield, 20)",
        "ts_zscore(yield, 250)",
    ]


def test_every_field_has_a_lookback() -> None:
    assert {f.name for f in FIELDS} == set(LOOKBACKS)
    for field in FIELDS:
        assert field.lookback == LOOKBACKS[field.name], field.name
