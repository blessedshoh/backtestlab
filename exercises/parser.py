r"""Exercise 2: a recursive-descent parser for the core of the formula language.

Fill in ``parse`` below, then check your work against the engine's own tests:

    pytest exercises/test_parser.py -m "not edge"      the grammar and its errors
    pytest exercises/test_parser.py                    everything, including the limits

Rules of the game
-----------------
- Work from walkthroughs/02_formula_parser.ipynb, not from the engine's source. Look at
  src/backtestlab/formula/parser.py only after your version passes.
- Never ``eval``, ``exec`` or ``compile`` the text. You read it one token at a time.
- Build the tree from the engine's node classes, imported below, so the tests can compare
  your tree with the expected one.

The core grammar (the full language adds calls and comparisons)
---------------------------------------------------------------
::

    sum     := term { ("+" | "-") term }        "+" and "-" group to the left
    term    := unary { ("*" | "/") unary }      so do "*" and "/", which bind tighter
    unary   := "-" unary | primary
    primary := NUMBER | NAME | "(" sum ")"

- NUMBER is ``[0-9]+(\.[0-9]+)?``; NAME is ``[A-Za-z_][A-Za-z0-9_]*`` and must be one of
  ``FIELD_NAMES``. Spaces, tabs and newlines between tokens are ignored.
- ``start`` is the index in the text where the node's token begins: the digit for a
  ``Number``, the name for a ``Ref``, the minus sign for a ``Neg``, the operator symbol for
  a ``BinOp``. ``ordinal`` numbers the ``Number`` nodes 0, 1, 2, ... from left to right.
  Parentheses make no node.

Errors (raise ``FormulaError(message, position)``; the first problem in the text wins)
-------------------------------------------------------------------------------------
- empty or blank text: position 0
- an unknown name: its start, with ``suggestion`` the closest field name, from
  ``get_close_matches(name.lower(), FIELD_NAMES, n=1, cutoff=0.6)`` (``None`` if empty)
- an unexpected token or character: its start. If the text ends too early (``1 +``),
  the position is ``len(text)``
- a ``(`` that is never closed: the position of that ``(``
- anything left over after a complete formula, such as ``1 + 2 )``: its start

Limits (the tests marked ``edge``)
----------------------------------
- Depth: each ``(`` and each unary ``-`` adds a level. Check *before* going deeper: if 50
  levels are already open, raise at the 51st one's position. This is why ten thousand
  ``(`` fail cleanly instead of overflowing Python's call stack.
- Nodes: count a ``Number`` or ``Ref`` when you read it, a ``Neg`` after its operand and a
  ``BinOp`` after its right side; the 201st node raises at its ``start``.
- Numbers: a literal so long that ``float`` makes it ``inf`` raises at its start.
- Length: text over 500 characters raises at position 500 with a message naming 500,
  unless an earlier problem (at a position below 500) is found first.
"""

import re  # noqa: F401
from difflib import get_close_matches  # noqa: F401

from backtestlab.formula import FIELDS, BinOp, FormulaError, Neg, Node, Number, Ref  # noqa: F401

FIELD_NAMES = tuple(f.name for f in FIELDS)
MAX_CHARACTERS = 500
MAX_NODES = 200
MAX_DEPTH = 50


def parse(text: str) -> Node:
    """Parse ``text`` in the core grammar above into a tree of engine nodes.

    ``parse("1 + 2 * 3")`` is ``BinOp("+", Number(1.0, 0, 0), BinOp("*", Number(2.0, 4, 1),
    Number(3.0, 8, 2), 6), 2)``: the arguments are op, left, right, start for ``BinOp``;
    value, start, ordinal for ``Number``; name, start for ``Ref``; operand, start for
    ``Neg``.

    A suggested shape: a small class holding the text, the current token and the counters,
    with one method per grammar rule (``_sum``, ``_term``, ``_unary``, ``_primary``).
    """
    raise NotImplementedError("your turn: tokenise, then one method per grammar rule")
