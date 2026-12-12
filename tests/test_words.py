"""Formulas read back in plain English; every sentence below is written by hand."""

import pytest

from backtestlab.formula import parse
from backtestlab.formula.words import in_words


@pytest.mark.parametrize(
    ("formula", "sentence"),
    [
        ("-delta(yield, 20)", "minus the change in the yield over the last 20 days"),
        (
            "rank(carry + rolldown)",
            "the rank of (the carry plus the roll-down) across maturities, from 0 to 1",
        ),
        (
            "if(yield > y3m, 1, -1)",
            "1 where the yield is greater than the 3-month yield, otherwise minus 1",
        ),
        ("2.5", "2.5"),
        ("yield / y10 * 2", "the yield divided by the 10-year yield times 2"),
        ("yield - (y2 - y5)", "the yield minus (the 2-year yield minus the 5-year yield)"),
        ("-(yield + 1)", "minus (the yield plus 1)"),
        ("(yield + 1) * 2", "(the yield plus 1) times 2"),
        ("yield <= 4", "the yield is at most 4"),
        ("yield != y2", "the yield differs from the 2-year yield"),
        ("ts_mean(returns, 5)", "the 5-day average of the return since the previous close"),
    ],
)
def test_in_words_examples(formula: str, sentence: str) -> None:
    assert in_words(parse(formula)) == sentence
