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
        # a call whose wording has a comma is bracketed as an operand, not on its own
        (
            "if(carry > 0, 1, -1) * yield",
            "(1 where the carry is greater than 0, otherwise minus 1) times the yield",
        ),
        (
            "yield * if(carry > 0, 1, -1)",
            "the yield times (1 where the carry is greater than 0, otherwise minus 1)",
        ),
        (
            "if(carry > 0, 1, -1) > yield",
            "(1 where the carry is greater than 0, otherwise minus 1) is greater than the yield",
        ),
        (
            "yield + rank(carry)",
            "the yield plus (the rank of the carry across maturities, from 0 to 1)",
        ),
        # a call that is an operand of a sign is bracketed, whichever edge its wording
        # runs on at; a call alone is not
        ("ts_mean(carry, 20)", "the 20-day average of the carry"),
        ("ts_mean(carry, 20) + yield", "(the 20-day average of the carry) plus the yield"),
        ("yield + ts_mean(carry, 20)", "the yield plus (the 20-day average of the carry)"),
        (
            "ts_zscore(carry, 250) * yield",
            "(the carry measured in standard deviations from its 250-day average) times the yield",
        ),
        (
            "yield * ts_zscore(carry, 250)",
            "the yield times (the carry measured in standard deviations from its 250-day average)",
        ),
        (
            "ts_mean(carry, 20) < ts_std(yield, 60)",
            (
                "(the 20-day average of the carry) is less than"
                " (the 60-day standard deviation of the yield)"
            ),
        ),
        # a minus in front of a call is bracketed as one operand too
        (
            "-ts_zscore(yield, 250) * carry",
            (
                "(minus the yield measured in standard deviations from its 250-day average)"
                " times the carry"
            ),
        ),
        ("carry * -ts_mean(yield, 5)", "the carry times (minus the 5-day average of the yield)"),
        ("-(yield + carry)", "minus (the yield plus the carry)"),
        ("2.5", "2.5"),
        ("yield / y10 * 2", "the yield divided by the 10-year yield times 2"),
        ("yield - (y2 - y5)", "the yield minus (the 2-year yield minus the 5-year yield)"),
        ("-(yield + 1)", "minus (the yield plus 1)"),
        ("(yield + 1) * 2", "(the yield plus 1) times 2"),
        ("yield <= 4", "the yield is at most 4"),
        ("yield != y2", "the yield differs from the 2-year yield"),
        (
            "ts_mean(returns, 5)",
            "the 5-day average of the return over cash since the previous close",
        ),
        # a comparison inside a call reads as a "whether" clause, in parentheses
        ("ts_mean(yield > 5, 20)", "the 20-day average of (whether the yield is greater than 5)"),
        (
            "rank(yield > y2)",
            (
                "the rank of (whether the yield is greater than the 2-year yield) across"
                " maturities, from 0 to 1"
            ),
        ),
        ("max(carry, yield <= 4)", "the larger of the carry and (whether the yield is at most 4)"),
        (
            "if(carry > 0, yield != y2, 0)",
            (
                "(whether the yield differs from the 2-year yield) where the carry is greater"
                " than 0, otherwise 0"
            ),
        ),
        # a window of 1 reads in the singular
        ("delta(yield, 1)", "the change in the yield over the last day"),
        ("delay(yield, 1)", "the yield as it was 1 day ago"),
        ("delay(yield, 2)", "the yield as it was 2 days ago"),
        ("ts_rank(yield, 1)", "where the yield stands within its last day, from 0 to 1"),
        ("ts_mean(yield, 1)", "the 1-day average of the yield"),
        ("ts_std(yield, 1)", "the 1-day standard deviation of the yield"),
        ("ts_sum(yield, 1)", "the 1-day sum of the yield"),
        (
            "ts_zscore(yield, 1)",
            "the yield measured in standard deviations from its 1-day average",
        ),
    ],
)
def test_in_words_examples(formula: str, sentence: str) -> None:
    assert in_words(parse(formula)) == sentence


def test_a_double_minus_before_a_call_is_bracketed_whole() -> None:
    """``--delta(yield, 20) * 2`` doubles the negated negation, not the 20 days."""
    assert in_words(parse("--delta(yield, 20) * 2")) == (
        "(minus (minus the change in the yield over the last 20 days)) times 2"
    )
