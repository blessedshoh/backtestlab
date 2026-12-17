"""Read a formula back in plain English.

Numbers read as written, a field reads as its ``description``, a call fills its operator's
``words`` template, and the arithmetic and comparison signs read as words (see ``_BINARY``).
An operand that is itself a sum, difference, product or quotient is put in
parentheses wherever the sentence would otherwise regroup. So is every call (and a minus
in front of a call) that is an operand of a sign: a template's words may begin or end with
its own text ("the 20-day average of {0}", "{0} measured in ... average"), so unbracketed
it would run on into the other side. A call anywhere else (alone, an argument, after a
minus) is not bracketed. A comparison reads as a clause;
as the argument of a call (other than the condition of ``if``) it reads "(whether ...)",
so that the call's own words cannot be read into it. A window of 1 reads in the singular.

References
----------
.. [1] A. V. Aho, M. S. Lam, R. Sethi, J. D. Ullman, *Compilers: Principles, Techniques,
   and Tools*, 2nd ed., sec. 2.2: precedence and associativity, which decide where the
   parentheses go.
"""

from backtestlab.formula.language import FIELDS, OPERATORS
from backtestlab.formula.tree import BinOp, Call, Neg, Node, Number, Ref, to_text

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
_SINGULAR_WORDS = {o.name: o.singular for o in OPERATORS if o.singular}
_WINDOW_ARGUMENT = {o.name: o.args.index("window") for o in OPERATORS if "window" in o.args}
_CONDITION = ("if", 0)  # the one argument a comparison fills as a plain clause


def _is_arithmetic(node: Node) -> bool:
    return isinstance(node, BinOp) and node.op in _ARITHMETIC


def _level(node: BinOp) -> int:
    return 1 if node.op in _ADDITIVE else 2


def _negates_a_call(node: Neg) -> bool:
    """Return whether ``node`` is one or more minuses in front of a call."""
    inner: Node = node
    while isinstance(inner, Neg):
        inner = inner.operand
    return isinstance(inner, Call)


def _operand(child: Node, parent: BinOp, *, right: bool) -> str:
    """Wording of one side of a binary operation, parenthesised if it would regroup."""
    text = in_words(child)
    if isinstance(child, Call) or (isinstance(child, Neg) and _negates_a_call(child)):
        return f"({text})"  # a template's text runs on at either edge; bracket it whole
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


def _argument(call: Call, index: int) -> str:
    """Word argument ``index`` of ``call``.

    Arithmetic goes in parentheses; a comparison reads "(whether ...)" except as the
    condition of ``if``.
    """
    arg = call.args[index]
    text = in_words(arg)
    if _is_arithmetic(arg):
        return f"({text})"
    if isinstance(arg, BinOp) and (call.name, index) != _CONDITION:
        return f"(whether {text})"
    return text


def _template(call: Call) -> str:
    """Return the operator's words, or its singular words when its window is 1."""
    position = _WINDOW_ARGUMENT.get(call.name)
    window = call.args[position] if position is not None else None
    if isinstance(window, Number) and window.value == 1.0 and call.name in _SINGULAR_WORDS:
        return _SINGULAR_WORDS[call.name]
    return _OPERATOR_WORDS[call.name]


def in_words(tree: Node) -> str:
    """Return the formula as an English sentence fragment.

    ``-delta(yield, 20)`` reads "minus the change in the yield over the last 20 days";
    ``a + b`` reads "a plus b" (``-``: minus, ``*``: times, ``/``: divided by);
    ``<``, ``>``, ``<=``, ``>=``, ``==``, ``!=`` read "is less than", "is greater than",
    "is at most", "is at least", "equals", "differs from". Template ``{i}`` is replaced by
    the wording of argument ``i``; an argument that is an arithmetic expression is
    parenthesised, and one that is a comparison reads "(whether ...)", except as the
    condition of ``if`` ("1 where the yield is greater than 4, otherwise 0"). A window of
    1 uses the operator's singular template ("over the last day", "1 day ago").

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
    parts = [_argument(tree, i) for i in range(len(tree.args))]
    return _template(tree).format(*parts)
