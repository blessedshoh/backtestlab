"""Read a formula back in plain English.

Numbers read as written, a field reads as its ``description``, a call fills its operator's
``words`` template, and the arithmetic and comparison signs read as words (see ``_BINARY``).
An operand that is itself a sum, difference, product or quotient is put in
parentheses wherever the sentence would otherwise regroup; comparisons read as clauses and
need none.

References
----------
.. [1] A. V. Aho, M. S. Lam, R. Sethi, J. D. Ullman, *Compilers: Principles, Techniques,
   and Tools*, 2nd ed., sec. 2.2: precedence and associativity, which decide where the
   parentheses go.
"""

from backtestlab.formula.language import FIELDS, OPERATORS
from backtestlab.formula.tree import BinOp, Neg, Node, Number, Ref, to_text

_BINARY = {
    "+": "plus",
    "-": "minus",
    "*": "times",
    "/": "divided by",
    "<": "is less than",
    ">": "is greater than",
    "<=": "is at most",
    ">=": "is at least",
    "==": "equals",
    "!=": "differs from",
}
_ADDITIVE = frozenset({"+", "-"})
_ARITHMETIC = frozenset({"+", "-", "*", "/"})
_FIELD_WORDS = {f.name: f.description for f in FIELDS}
_OPERATOR_WORDS = {o.name: o.words for o in OPERATORS}


def _is_arithmetic(node: Node) -> bool:
    return isinstance(node, BinOp) and node.op in _ARITHMETIC


def _level(node: BinOp) -> int:
    return 1 if node.op in _ADDITIVE else 2


def _operand(child: Node, parent: BinOp, *, right: bool) -> str:
    """Wording of one side of a binary operation, parenthesised if it would regroup."""
    text = in_words(child)
    if isinstance(child, BinOp):
        if child.op not in _ARITHMETIC:
            return f"({text})"  # a comparison inside any operation
        if parent.op in _ARITHMETIC:
            lower = _level(child) < _level(parent)
            if lower or (right and _level(child) == _level(parent)):
                return f"({text})"
    elif right and isinstance(child, Neg):
        return f"({text})"
    return text


def in_words(tree: Node) -> str:
    """Return the formula as an English sentence fragment.

    ``-delta(yield, 20)`` reads "minus the change in the yield over the last 20 days";
    ``a + b`` reads "a plus b" (``-``: minus, ``*``: times, ``/``: divided by);
    ``<``, ``>``, ``<=``, ``>=``, ``==``, ``!=`` read "is less than", "is greater than",
    "is at most", "is at least", "equals", "differs from". Template ``{i}`` is replaced by
    the wording of argument ``i``; an argument that is an arithmetic expression is
    parenthesised.

    References
    ----------
    .. [1] Aho et al., *Compilers*, 2nd ed., sec. 2.2: precedence and associativity.
    """
    if isinstance(tree, Number):
        return to_text(tree)
    if isinstance(tree, Ref):
        return _FIELD_WORDS[tree.name]
    if isinstance(tree, Neg):
        inner = in_words(tree.operand)
        wrap = isinstance(tree.operand, (BinOp, Neg))
        return f"minus ({inner})" if wrap else f"minus {inner}"
    if isinstance(tree, BinOp):
        left = _operand(tree.left, tree, right=False)
        right = _operand(tree.right, tree, right=True)
        return f"{left} {_BINARY[tree.op]} {right}"
    parts = [f"({in_words(a)})" if _is_arithmetic(a) else in_words(a) for a in tree.args]
    return _OPERATOR_WORDS[tree.name].format(*parts)
