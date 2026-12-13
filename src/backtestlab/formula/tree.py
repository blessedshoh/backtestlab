"""The syntax tree of a formula, and the functions that read it.

References
----------
.. [1] A. V. Aho, M. S. Lam, R. Sethi, J. D. Ullman, *Compilers: Principles, Techniques,
   and Tools*, 2nd ed., sec. 2.2 and 4.1: abstract syntax trees for expression grammars.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from backtestlab.formula.language import OPERATORS

BinOpName = Literal["+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!="]


@dataclass(frozen=True, slots=True)
class Number:
    """A numeric literal. ``ordinal`` counts every numeric literal left to right from 0."""

    value: float
    start: int = field(compare=False)
    ordinal: int


@dataclass(frozen=True, slots=True)
class Ref:
    """A field reference such as ``yield``."""

    name: str
    start: int = field(compare=False)


@dataclass(frozen=True, slots=True)
class Call:
    """An operator call such as ``delta(yield, 20)``; ``start`` is the operator name."""

    name: str
    args: tuple["Node", ...]
    start: int = field(compare=False)


@dataclass(frozen=True, slots=True)
class Neg:
    """Unary minus; ``start`` is the minus sign."""

    operand: "Node"
    start: int = field(compare=False)


@dataclass(frozen=True, slots=True)
class BinOp:
    """A binary operation; ``start`` is the operator symbol."""

    op: BinOpName
    left: "Node"
    right: "Node"
    start: int = field(compare=False)


Node = Number | Ref | Call | Neg | BinOp

_COMPARISONS = frozenset({"<", ">", "<=", ">=", "==", "!="})
_ATOM, _NEG, _MUL, _ADD, _CMP = 5, 4, 3, 2, 1


def _precedence(node: Node) -> int:
    if isinstance(node, BinOp):
        if node.op in _COMPARISONS:
            return _CMP
        return _ADD if node.op in {"+", "-"} else _MUL
    return _NEG if isinstance(node, Neg) else _ATOM


def _number_text(value: float) -> str:
    r"""Write a non-negative finite float as ``\d+(\.\d+)?``, never with an exponent."""
    if value == int(value):
        return str(int(value))
    return format(Decimal(repr(value)), "f")


def to_text(node: Node) -> str:
    """Return the formula text of ``node`` with the fewest parentheses that keep its shape.

    Operators are written with spaces around binary signs. Parentheses appear only where
    precedence or associativity would otherwise regroup: ``-`` and ``/`` and the
    comparisons group to the left (comparisons do not chain at all), so an equal-precedence
    right operand, or a comparison on either side of a comparison, is parenthesised.
    ``parse(to_text(t)) == t`` for every tree the parser can produce.

    References
    ----------
    .. [1] A. V. Aho et al., *Compilers*, 2nd ed., sec. 2.2: precedence and left
       associativity in an expression grammar.
    """
    if isinstance(node, Number):
        return _number_text(node.value)
    if isinstance(node, Ref):
        return node.name
    if isinstance(node, Call):
        return f"{node.name}({', '.join(to_text(a) for a in node.args)})"
    if isinstance(node, Neg):
        inner = to_text(node.operand)
        return f"-({inner})" if _precedence(node.operand) < _NEG else f"-{inner}"
    level = _precedence(node)
    left = to_text(node.left)
    right = to_text(node.right)
    left_child = _precedence(node.left)
    if left_child < level or (level == _CMP and left_child == level):
        left = f"({left})"
    if _precedence(node.right) <= level:
        right = f"({right})"
    return f"{left} {node.op} {right}"


def node_count(node: Node) -> int:
    """Return the number of nodes in the tree: ``1`` plus the count of every child."""
    if isinstance(node, Call):
        return 1 + sum(node_count(a) for a in node.args)
    if isinstance(node, Neg):
        return 1 + node_count(node.operand)
    if isinstance(node, BinOp):
        return 1 + node_count(node.left) + node_count(node.right)
    return 1


def numbers(node: Node) -> tuple[Number, ...]:
    """Return every numeric literal of the tree, in ordinal (left-to-right) order."""
    if isinstance(node, Number):
        return (node,)
    if isinstance(node, Call):
        return tuple(n for a in node.args for n in numbers(a))
    if isinstance(node, Neg):
        return numbers(node.operand)
    if isinstance(node, BinOp):
        return numbers(node.left) + numbers(node.right)
    return ()


_WINDOW_SLOTS = {op.name: tuple(kind == "window" for kind in op.args) for op in OPERATORS}


def window_ordinals(tree: Node) -> frozenset[int]:
    """Return the ordinals of the numeric literals that sit directly in a window argument.

    A literal is a window when it is itself the argument of an operator whose argument kind
    is ``"window"``; a literal inside a series argument (``delta(yield, 5) * 2``, the 2) is
    a constant, not a window.
    """
    if isinstance(tree, Call):
        slots = _WINDOW_SLOTS.get(tree.name, ())
        found: set[int] = set()
        for i, arg in enumerate(tree.args):
            if isinstance(arg, Number) and i < len(slots) and slots[i]:
                found.add(arg.ordinal)
            else:
                found |= window_ordinals(arg)
        return frozenset(found)
    if isinstance(tree, Neg):
        return window_ordinals(tree.operand)
    if isinstance(tree, BinOp):
        return window_ordinals(tree.left) | window_ordinals(tree.right)
    return frozenset()


def replace_numbers(tree: Node, values: Mapping[int, float]) -> Node:
    """Return a new tree in which the literals named by ordinal take the given values.

    Every other node, and every literal whose ordinal is not a key, is unchanged. The
    result is not re-checked here: print it with ``to_text`` and ``parse`` the text to
    apply the parser's limits.
    """
    if isinstance(tree, Number):
        if tree.ordinal in values:
            return Number(values[tree.ordinal], tree.start, tree.ordinal)
        return tree
    if isinstance(tree, Call):
        return Call(tree.name, tuple(replace_numbers(a, values) for a in tree.args), tree.start)
    if isinstance(tree, Neg):
        return Neg(replace_numbers(tree.operand, values), tree.start)
    if isinstance(tree, BinOp):
        return BinOp(
            tree.op,
            replace_numbers(tree.left, values),
            replace_numbers(tree.right, values),
            tree.start,
        )
    return tree
