"""Window ordinals and number replacement, checked against hand-written formulas."""

from backtestlab.formula import parse, replace_numbers, to_text, window_ordinals


def test_window_ordinals() -> None:
    assert window_ordinals(parse("ts_mean(yield, 20) > 5")) == {0}
    assert window_ordinals(parse("delta(yield, 5) * 2")) == {0}
    assert window_ordinals(parse("if(yield > 3, 1, -1)")) == frozenset()


def test_replace_numbers_round_trips() -> None:
    tree = parse("ts_mean(yield, 20) > 5 + delta(yield, 5) * 2")
    swapped = replace_numbers(tree, {0: 30, 3: 7})
    assert to_text(swapped) == "ts_mean(yield, 30) > 5 + delta(yield, 5) * 7"
    assert to_text(replace_numbers(tree, {})) == to_text(tree)
