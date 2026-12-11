"""Properties of the parser: printing then parsing is the identity, and parsing never misbehaves."""

import string
import time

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


@given(_TEXTS)
@settings(max_examples=1000, deadline=None)
def test_parse_returns_a_tree_or_raises_formula_error_quickly(text: str) -> None:
    started = time.perf_counter()
    outcome: Node | FormulaError
    try:
        outcome = parse(text)
    except FormulaError as error:
        outcome = error
    assert time.perf_counter() - started < 0.05
    if isinstance(outcome, FormulaError):
        assert 0 <= outcome.position <= max(len(text), 500)
        assert outcome.message
    else:
        assert isinstance(outcome, Number | Ref | Call | Neg | BinOp)
