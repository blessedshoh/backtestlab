"""The core grammar: numbers, field names, ``+ - * /``, unary minus and parentheses.

Precedence, positions, ordinals, the errors this grammar can raise, and the limits (500
characters, 200 nodes, depth 50). Every test takes ``impl``, the module whose ``parse`` is
checked: the engine's ``backtestlab.formula.parser`` here, your ``exercises/parser.py`` in
``exercises/test_parser.py``. Calls, windows and comparisons are in ``test_parser.py``.
"""

from typing import Protocol

import pytest

from backtestlab.formula import BinOp, FormulaError, Neg, Node, Number, Ref, node_count


class ParserImpl(Protocol):
    """What these tests need from ``impl``."""

    def parse(self, text: str) -> Node: ...


def err(impl: ParserImpl, text: str) -> FormulaError:
    with pytest.raises(FormulaError) as info:
        impl.parse(text)
    return info.value


def test_precedence_multiplication_binds_tighter(impl: ParserImpl) -> None:
    tree = impl.parse("1 + 2 * 3")
    product = BinOp("*", Number(2.0, 4, 1), Number(3.0, 8, 2), 6)
    assert tree == BinOp("+", Number(1.0, 0, 0), product, 2)


def test_subtraction_is_left_associative(impl: ParserImpl) -> None:
    tree = impl.parse("1 - 2 - 3")
    assert tree == BinOp(
        "-", BinOp("-", Number(1.0, 0, 0), Number(2.0, 4, 1), 2), Number(3.0, 8, 2), 6
    )


def test_unary_minus_is_below_multiplication(impl: ParserImpl) -> None:
    assert impl.parse("-yield * 2") == BinOp("*", Neg(Ref("yield", 1), 0), Number(2.0, 9, 0), 7)


def test_unknown_name_without_suggestion(impl: ParserImpl) -> None:
    e = err(impl, "zzzzzz")
    assert e.position == 0
    assert e.suggestion is None
    assert "did you mean" not in str(e)


def test_uppercase_name_is_unknown_with_lowercase_suggestion(impl: ParserImpl) -> None:
    e = err(impl, "Yield")
    assert e.position == 0
    assert e.suggestion == "yield"


def test_unclosed_parenthesis_points_at_the_open_one(impl: ParserImpl) -> None:
    assert err(impl, "1 + (2 * 3").position == 4


def test_stray_token(impl: ParserImpl) -> None:
    assert err(impl, "1 + 2 )").position == 6
    assert err(impl, "yield carry").position == 6
    assert err(impl, "1 $ 2").position == 2
    assert err(impl, "1 + * 2").position == 4
    assert err(impl, "1 +").position == 3


def test_empty_text(impl: ParserImpl) -> None:
    assert err(impl, "").position == 0
    assert err(impl, "   ").position == 0


@pytest.mark.edge
def test_over_500_characters(impl: ParserImpl) -> None:
    assert impl.parse("1" + " " * 499) is not None
    e = err(impl, "1" + " " * 500)
    assert e.position == 500
    assert "500" in e.message


@pytest.mark.edge
def test_over_200_nodes(impl: ParserImpl) -> None:
    # 100 numbers and 99 operators: 199 nodes, inside the limit.
    assert node_count(impl.parse("+".join(["1"] * 100))) == 199
    # 101 numbers and 100 operators: 201 nodes. The 201st node is the last operator.
    text = "+".join(["1"] * 101)
    e = err(impl, text)
    assert "200" in e.message
    assert e.position == text.rindex("+")


@pytest.mark.edge
def test_depth_limit_enforced_without_recursion_error(impl: ParserImpl) -> None:
    e = err(impl, "(" * 10_000)
    assert e.position == 50
    assert "50" in e.message
    assert impl.parse("(" * 50 + "1" + ")" * 50) is not None


@pytest.mark.edge
def test_depth_limit_applies_to_unary_minus(impl: ParserImpl) -> None:
    assert err(impl, "-" * 100).position == 50
    assert impl.parse("-" * 50 + "1") is not None


@pytest.mark.edge
def test_early_error_beats_length_error_but_late_error_does_not(impl: ParserImpl) -> None:
    assert err(impl, "1 $ " + " " * 600).position == 2
    assert err(impl, "1" + " " * 600 + "$").position == 500


@pytest.mark.edge
def test_number_too_large_is_an_error_not_infinity(impl: ParserImpl) -> None:
    assert err(impl, "9" * 400).position == 0
