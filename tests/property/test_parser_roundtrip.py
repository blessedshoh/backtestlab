"""Properties of the parser: printing then parsing is the identity, and parsing never misbehaves."""

import string
import sys
from collections import Counter
from types import FrameType

from hypothesis import given, settings
from hypothesis import strategies as st

from backtestlab.formula import (
    FIELDS,
    OPERATORS,
    BinOp,
    BinOpName,
    Call,
    FormulaError,
    Neg,
    Node,
    Number,
    Ref,
    node_count,
    parse,
    to_text,
)
from backtestlab.formula import parser as parser_module

_BINOPS: tuple[BinOpName, ...] = ("+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!=")

_PLAIN = st.one_of(
    st.integers(min_value=0, max_value=10**6).map(float),
    st.decimals(min_value=0, max_value=1000, places=3, allow_nan=False).map(float),
)
_NUMBERS = _PLAIN.map(lambda v: Number(v, 0, 0))
_WINDOWS = st.integers(min_value=1, max_value=2520).map(lambda w: Number(float(w), 0, 0))
_REFS = st.sampled_from([f.name for f in FIELDS]).map(lambda n: Ref(n, 0))


def _extend(children: st.SearchStrategy[Node]) -> st.SearchStrategy[Node]:
    calls = st.sampled_from(OPERATORS).flatmap(
        lambda op: st.tuples(*[children if a == "series" else _WINDOWS for a in op.args]).map(
            lambda args: Call(op.name, args, 0)
        )
    )
    return st.one_of(
        calls,
        children.map(lambda x: Neg(x, 0)),
        st.tuples(st.sampled_from(_BINOPS), children, children).map(
            lambda t: BinOp(t[0], t[1], t[2], 0)
        ),
    )


_TREES = st.recursive(st.one_of(_NUMBERS, _REFS), _extend, max_leaves=12)


def _renumber(node: Node, counter: list[int]) -> Node:
    """Give every number its left-to-right ordinal, as the parser does."""
    if isinstance(node, Number):
        counter[0] += 1
        return Number(node.value, 0, counter[0] - 1)
    if isinstance(node, Ref):
        return node
    if isinstance(node, Neg):
        return Neg(_renumber(node.operand, counter), 0)
    if isinstance(node, Call):
        return Call(node.name, tuple(_renumber(a, counter) for a in node.args), 0)
    left = _renumber(node.left, counter)
    return BinOp(node.op, left, _renumber(node.right, counter), 0)


@given(_TREES)
@settings(max_examples=500, deadline=None)
def test_parse_of_to_text_is_the_identity(tree: Node) -> None:
    tree = _renumber(tree, [0])
    assert node_count(tree) <= 200
    assert parse(to_text(tree)) == tree


_ALPHABET = string.ascii_letters + string.digits + " .,()+-*/<>=!_$"
_CHUNKS = st.sampled_from(
    [f.name for f in FIELDS]
    + [o.name for o in OPERATORS]
    + ["(", ")", ",", " ", "1", "20", "2.5", "+", "-", "*", "/", "<", "<=", "==", "!=", ">"]
)
_TEXTS = st.one_of(
    st.text(alphabet=_ALPHABET, max_size=600),
    st.lists(_CHUNKS, max_size=300).map("".join).map(lambda s: s[:600]),
)


# Calls into parser.py per token scanned. Each token goes through at most the five grammar
# levels (expression, sum, term, unary, primary), each with one or two operator checks, an
# advance and the depth and node counters: about ten calls (the worst of 20,000 random texts
# is 9.9, for nested opening brackets). Twice that leaves room without hiding a quadratic.
_CALLS_PER_TOKEN = 20


def _parse_counting_calls(text: str) -> tuple[Node | FormulaError, Counter[str]]:
    """Parse ``text`` and count the function calls made inside ``parser.py``, by name."""
    calls: Counter[str] = Counter()
    source = parser_module.__file__

    def profile(frame: FrameType, event: str, _arg: object) -> None:
        if event == "call" and frame.f_code.co_filename == source:
            calls[frame.f_code.co_name] += 1

    outcome: Node | FormulaError
    sys.setprofile(profile)
    try:
        outcome = parse(text)
    except FormulaError as error:
        outcome = error
    finally:
        sys.setprofile(None)
    return outcome, calls


@given(_TEXTS)
@settings(max_examples=1000, deadline=None)
def test_parse_returns_a_tree_or_raises_formula_error_in_linear_work(text: str) -> None:
    """Parsing does work linear in the text: a deterministic count, not a stopwatch.

    Every scan but the last consumes at least one character, so there are at most
    ``len(text) + 1`` scans, and at most ``_CALLS_PER_TOKEN`` calls per scan.
    """
    outcome, calls = _parse_counting_calls(text)
    assert calls["_scan"] <= len(text) + 1
    assert sum(calls.values()) <= _CALLS_PER_TOKEN * (calls["_scan"] + 1)
    if isinstance(outcome, FormulaError):
        assert 0 <= outcome.position <= max(len(text), 500)
        assert outcome.message
    else:
        assert isinstance(outcome, Number | Ref | Call | Neg | BinOp)


def test_ten_thousand_brackets_stop_at_the_depth_limit() -> None:
    """The worst text for the stack: it fails at the 51st bracket, after 51 scans."""
    outcome, calls = _parse_counting_calls("(" * 10_000)
    assert isinstance(outcome, FormulaError)
    assert outcome.position == 50
    assert calls["_scan"] == 51
