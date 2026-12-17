"""Parser behaviour beyond the core grammar: calls, windows, comparisons, the catalogue.

Precedence, the core errors and the limits are in ``test_parser_core.py``, which exercise 2
reuses.
"""

import pytest

from backtestlab.formula import (
    FIELDS,
    OPERATORS,
    BinOp,
    Call,
    FormulaError,
    node_count,
    numbers,
    parse,
    to_text,
)


def test_ordinals_count_numbers_left_to_right() -> None:
    tree = parse("delta(yield, 20) / ts_std(yield, 60)")
    assert [(n.value, n.ordinal) for n in numbers(tree)] == [(20.0, 0), (60.0, 1)]


def test_comparison_is_lowest_precedence() -> None:
    tree = parse("yield + 1 > carry")
    assert isinstance(tree, BinOp)
    assert tree.op == ">"
    assert isinstance(tree.left, BinOp)
    assert tree.left.op == "+"


def test_if_call_takes_three_arguments() -> None:
    tree = parse("if(yield > 4, 1, -1)")
    assert isinstance(tree, Call)
    assert tree.name == "if"
    assert len(tree.args) == 3


def test_whitespace_is_free() -> None:
    assert parse("  -  delta( yield ,20 )  ") == parse("-delta(yield, 20)")


def test_to_text_uses_minimal_parentheses() -> None:
    assert to_text(parse("(1 + 2) * 3")) == "(1 + 2) * 3"
    assert to_text(parse("((1 * 2)) + 3")) == "1 * 2 + 3"
    assert to_text(parse("1 - (2 - 3)")) == "1 - (2 - 3)"
    assert to_text(parse("-(yield + 1)")) == "-(yield + 1)"
    assert to_text(parse("-delta(yield, 20)")) == "-delta(yield, 20)"


def test_node_count() -> None:
    assert node_count(parse("-delta(yield, 20)")) == 4


def test_every_operator_has_words_for_each_argument() -> None:
    for op in OPERATORS:
        for i in range(len(op.args)):
            assert "{" + str(i) + "}" in op.words, op.name


def test_fields_in_spec_order() -> None:
    assert [f.name for f in FIELDS] == [
        "yield", "returns", "carry", "rolldown", "maturity",
        "y3m", "y2", "y5", "y10", "level", "slope", "curvature",
    ]  # fmt: skip
    assert next(f for f in FIELDS if f.name == "yield").description == "the yield"


def test_operator_catalogue() -> None:
    kinds = ("elementwise", "time", "cross")
    by_kind = {k: [o.name for o in OPERATORS if o.kind == k] for k in kinds}
    assert by_kind["elementwise"] == ["abs", "sign", "log", "min", "max", "if"]
    assert by_kind["time"] == [
        "delay", "delta", "ts_mean", "ts_std", "ts_zscore", "ts_rank", "ts_sum",
    ]  # fmt: skip
    assert by_kind["cross"] == ["rank", "zscore", "demean"]


def err(text: str) -> FormulaError:
    with pytest.raises(FormulaError) as info:
        parse(text)
    return info.value


def test_unknown_field_with_suggestion() -> None:
    e = err("-delta(yeild, 20)")
    assert e.position == 7
    assert e.suggestion == "yield"
    assert str(e) == "unknown field `yeild` at 7; did you mean `yield`?"


def test_unknown_function_with_suggestion() -> None:
    e = err("ts_mea(yield, 5)")
    assert e.position == 0
    assert e.suggestion == "ts_mean"
    assert "unknown function `ts_mea`" in str(e)


def test_field_called_as_function() -> None:
    e = err("yield(3)")
    assert e.position == 0
    assert "field" in e.message


def test_operator_name_without_call() -> None:
    e = err("abs + 1")
    assert e.position == 0
    assert "abs(" in e.message


def test_if_is_not_a_field() -> None:
    assert err("if + 1").position == 0


def test_wrong_argument_count() -> None:
    e = err("1 + delta(yield)")
    assert e.position == 4
    assert "2" in e.message
    assert "1" in e.message
    assert err("abs(yield, carry)").position == 0


def test_non_integer_window() -> None:
    e = err("ts_mean(yield, 2.5)")
    assert e.position == 15


def test_window_must_be_a_literal() -> None:
    assert err("ts_mean(yield, carry)").position == 15
    assert err("ts_mean(yield, -5)").position == 15
    assert err("ts_mean(yield, 5.0)").position == 15


def test_window_bounds() -> None:
    assert err("ts_mean(yield, 0)").position == 15
    assert err("ts_mean(yield, 2521)").position == 15
    assert parse("ts_mean(yield, 1)") is not None
    assert parse("ts_mean(yield, 2520)") is not None


def test_unclosed_call_points_at_the_function() -> None:
    assert err("delta(yield, 20").position == 5


def test_missing_comma() -> None:
    assert err("min(1 2)").position == 6


def test_comparison_does_not_chain() -> None:
    e = err("1 < 2 < 3")
    assert e.position == 6
    assert parse("(1 < 2) < 3") is not None


def test_depth_limit_applies_to_calls() -> None:
    assert err("abs(" * 60 + "1" + ")" * 60).position == 200


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("delta + 1", "delta"),
        ("yield(1)", "yield"),
        ("delta(yield)", "delta"),
        ("delta(yield, 0)", "delta"),
        ("delta(yield, 2.5)", "delta"),
        ("delta(yield, carry)", "delta"),
        ("yeild", None),
        ("1 +", None),
    ],
)
def test_an_error_names_the_field_or_operator_it_is_about(text: str, name: str | None) -> None:
    with pytest.raises(FormulaError) as caught:
        parse(text)
    assert caught.value.name == name
