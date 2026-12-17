"""A recursive-descent parser for formula text, with errors that say where and what to try.

The grammar, lowest precedence first (``cmp`` is one of ``< > <= >= == !=``)::

    expression := sum [ cmp sum ]          comparisons do not chain
    sum        := term { ("+" | "-") term }
    term       := unary { ("*" | "/") unary }
    unary      := "-" unary | primary
    primary    := NUMBER | NAME | NAME "(" [ expression { "," expression } ] ")"
                | "(" expression ")"

Limits: 500 characters, 200 nodes, nesting depth 50 (parentheses, call arguments and
unary minus each add one level). Window arguments of time-series operators must be integer
literals from 1 to 2520. The depth is an explicit counter checked *before* recursing, so a
hostile text such as ten thousand opening parentheses fails with a ``FormulaError`` at the
51st one and never reaches the interpreter's recursion limit.

Nothing here evaluates the text: it is only ever tokenised and parsed.

References
----------
.. [1] A. V. Aho, M. S. Lam, R. Sethi, J. D. Ullman, *Compilers: Principles, Techniques,
   and Tools*, 2nd ed., sec. 2.4: recursive-descent parsing and operator precedence.
"""

import math
import re
from dataclasses import dataclass
from difflib import get_close_matches

from backtestlab.formula.language import FIELDS, OPERATORS, Operator
from backtestlab.formula.tree import BinOp, BinOpName, Call, Neg, Node, Number, Ref, to_text

MAX_CHARACTERS = 500
MAX_NODES = 200
MAX_DEPTH = 50
MIN_WINDOW = 1
MAX_WINDOW = 2520

_FIELD_NAMES = tuple(f.name for f in FIELDS)
_OPERATORS = {o.name: o for o in OPERATORS}
_COMPARISONS: frozenset[str] = frozenset({"<", ">", "<=", ">=", "==", "!="})
_TOKEN = re.compile(
    r"[ \t\r\n]*(?:(?P<num>[0-9]+(?:\.[0-9]+)?)|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op><=|>=|==|!=|[-+*/<>(),]))",
    re.ASCII,
)
_BLANK = re.compile(r"[ \t\r\n]*", re.ASCII)


class FormulaError(ValueError):
    """The formula text cannot be parsed or breaks a limit.

    Attributes
    ----------
    message
        What is wrong, without the position.
    position
        Zero-based index into the text of the offending character.
    suggestion
        A close valid name, if there is one.
    name
        The known field or operator the error is about (a function written without
        arguments, a field written as a function, the wrong number of arguments, a bad
        window), or ``None`` for unknown names, syntax and size limits.
    """

    def __init__(
        self,
        message: str,
        position: int,
        suggestion: str | None = None,
        *,
        name: str | None = None,
    ) -> None:
        super().__init__(message, position, suggestion)
        self.message = message
        self.position = position
        self.suggestion = suggestion
        self.name = name

    def __str__(self) -> str:
        """Read like ``unknown field `yeild` at 9; did you mean `yield`?``."""
        text = f"{self.message} at {self.position}"
        if self.suggestion is not None:
            text += f"; did you mean `{self.suggestion}`?"
        return text


@dataclass(frozen=True, slots=True)
class _Token:
    kind: str
    text: str
    start: int


def _suggest(name: str, choices: tuple[str, ...]) -> str | None:
    matches = get_close_matches(name.lower(), choices, n=1, cutoff=0.6)
    return matches[0] if matches else None


class _Parser:
    """One parse of one text; holds the cursor, the node count, depth and ordinal counters."""

    def __init__(self, text: str) -> None:
        self._text = text
        self._pos = 0
        self._token = self._scan()
        self._nodes = 0
        self._depth = 0
        self._ordinal = 0

    # -- tokens ---------------------------------------------------------------------------
    def _scan(self) -> _Token:
        match = _TOKEN.match(self._text, self._pos)
        if match is None:
            blank = _BLANK.match(self._text, self._pos)
            start = blank.end() if blank is not None else self._pos
            if start >= len(self._text):
                return _Token("eof", "", start)
            return _Token("bad", self._text[start], start)
        self._pos = match.end()
        for kind in ("num", "name", "op"):
            lexeme = match.group(kind)
            if lexeme is not None:
                return _Token(kind, lexeme, match.start(kind))
        raise AssertionError(match.group())  # unreachable: every alternative is a group

    def _advance(self) -> _Token:
        current = self._token
        if current.kind not in {"eof", "bad"}:
            self._token = self._scan()
        return current

    def _at_end(self) -> bool:
        return self._token.kind == "eof"

    def _is_op(self, *ops: str) -> bool:
        return self._token.kind == "op" and self._token.text in ops

    def _unexpected(self, token: _Token) -> FormulaError:
        if token.kind == "eof":
            return FormulaError("the formula ends too early", token.start)
        if token.kind == "bad":
            return FormulaError(f"unexpected character `{token.text}`", token.start)
        if token.text == ")":
            return FormulaError("`)` has no matching `(`", token.start)
        return FormulaError(f"unexpected `{token.text}`", token.start)

    # -- limits ---------------------------------------------------------------------------
    def _enter(self, start: int) -> None:
        if self._depth >= MAX_DEPTH:
            msg = f"nested more than {MAX_DEPTH} levels deep"
            raise FormulaError(msg, start)
        self._depth += 1

    def _leave(self) -> None:
        self._depth -= 1

    def _tick(self, start: int) -> None:
        self._nodes += 1
        if self._nodes > MAX_NODES:
            msg = f"more than {MAX_NODES} nodes; shorten the formula"
            raise FormulaError(msg, start)

    # -- grammar --------------------------------------------------------------------------
    def parse(self) -> Node:
        if self._at_end():
            msg = "the formula is empty"
            raise FormulaError(msg, 0)
        node = self._expression()
        if not self._at_end():
            raise self._unexpected(self._token)
        return node

    def _expression(self) -> Node:
        left = self._sum()
        if self._is_op(*_COMPARISONS):
            op = self._advance()
            right = self._sum()
            self._tick(op.start)
            left = BinOp(_binop(op.text), left, right, op.start)
            if self._is_op(*_COMPARISONS):
                msg = (
                    f"comparisons cannot be chained: `{self._token.text}` follows "
                    f"`{op.text}`; add parentheses"
                )
                raise FormulaError(msg, self._token.start)
        return left

    def _sum(self) -> Node:
        left = self._term()
        while self._is_op("+", "-"):
            op = self._advance()
            right = self._term()
            self._tick(op.start)
            left = BinOp(_binop(op.text), left, right, op.start)
        return left

    def _term(self) -> Node:
        left = self._unary()
        while self._is_op("*", "/"):
            op = self._advance()
            right = self._unary()
            self._tick(op.start)
            left = BinOp(_binop(op.text), left, right, op.start)
        return left

    def _unary(self) -> Node:
        if self._is_op("-"):
            minus = self._advance()
            self._enter(minus.start)
            operand = self._unary()
            self._leave()
            self._tick(minus.start)
            return Neg(operand, minus.start)
        return self._primary()

    def _primary(self) -> Node:
        token = self._token
        if token.kind == "num":
            self._advance()
            value = float(token.text)
            if math.isinf(value):
                msg = "the number is too large"
                raise FormulaError(msg, token.start)
            self._tick(token.start)
            ordinal = self._ordinal
            self._ordinal += 1
            return Number(value, token.start, ordinal)
        if token.kind == "name":
            self._advance()
            if self._is_op("("):
                return self._call(token)
            return self._reference(token)
        if self._is_op("("):
            self._enter(token.start)
            self._advance()
            inner = self._expression()
            self._close(token)
            self._leave()
            return inner
        raise self._unexpected(token)

    def _close(self, opening: _Token) -> None:
        """Consume the ``)`` that closes ``opening``, or say what is wrong."""
        if self._is_op(")"):
            self._advance()
        elif self._at_end():
            msg = "unclosed `(`"
            raise FormulaError(msg, opening.start)
        else:
            raise self._unexpected(self._token)

    def _reference(self, name: _Token) -> Node:
        if name.text in _FIELD_NAMES:
            self._tick(name.start)
            return Ref(name.text, name.start)
        if name.text in _OPERATORS:
            msg = f"`{name.text}` is a function; write it with arguments, as {name.text}(...)"
            raise FormulaError(msg, name.start, name=name.text)
        msg = f"unknown field `{name.text}`"
        raise FormulaError(msg, name.start, _suggest(name.text, _FIELD_NAMES))

    def _call(self, name: _Token) -> Node:
        operator = _OPERATORS.get(name.text)
        if operator is None:
            if name.text in _FIELD_NAMES:
                msg = f"`{name.text}` is a field, not a function; drop the parentheses"
                raise FormulaError(msg, name.start, name=name.text)
            msg = f"unknown function `{name.text}`"
            raise FormulaError(msg, name.start, _suggest(name.text, tuple(_OPERATORS)))
        self._enter(name.start)
        opening = self._advance()
        args: list[Node] = []
        if self._is_op(")"):
            self._advance()
        else:
            while True:
                args.append(self._expression())
                if self._is_op(","):
                    self._advance()
                    continue
                self._close(opening)
                break
        self._leave()
        self._check_arguments(operator, name, args)
        self._tick(name.start)
        return Call(operator.name, tuple(args), name.start)

    def _check_arguments(self, operator: Operator, name: _Token, args: list[Node]) -> None:
        if len(args) != len(operator.args):
            msg = (
                f"`{operator.name}` takes {len(operator.args)} argument(s) but got "
                f"{len(args)}; for example {operator.example}"
            )
            raise FormulaError(msg, name.start, name=operator.name)
        for kind, arg in zip(operator.args, args, strict=True):
            if kind == "window":
                self._check_window(operator, arg)

    def _check_window(self, operator: Operator, arg: Node) -> None:
        bounds = f"a whole number of days from {MIN_WINDOW} to {MAX_WINDOW}"
        if not isinstance(arg, Number):
            msg = (
                f"the window of `{operator.name}` must be {bounds}, written as a plain "
                f"number, not `{to_text(arg)}`"
            )
            raise FormulaError(msg, arg.start, name=operator.name)
        if "." in self._literal(arg):
            msg = f"the window of `{operator.name}` must be {bounds}, not {to_text(arg)}"
            raise FormulaError(msg, arg.start, name=operator.name)
        if not MIN_WINDOW <= arg.value <= MAX_WINDOW:
            msg = f"the window of `{operator.name}` must be {bounds}, not {to_text(arg)}"
            raise FormulaError(msg, arg.start, name=operator.name)

    def _literal(self, number: Number) -> str:
        match = _TOKEN.match(self._text, number.start)
        return match.group("num") if match is not None else ""


def _binop(text: str) -> BinOpName:
    """Narrow an operator token's text to the ``BinOpName`` literal type."""
    for op in ("+", "-", "*", "/", "<", ">", "<=", ">=", "==", "!="):
        if op == text:
            return op
    msg = f"not a binary operator: {text}"
    raise AssertionError(msg)


def parse(text: str) -> Node:
    """Parse formula text into a tree.

    The text must satisfy the grammar in the module docstring and the limits of 500
    characters, 200 nodes and nesting depth 50. Windows (the second argument of the
    time-series operators) must be integer literals from 1 to 2520. A problem raises
    ``FormulaError`` whose ``position`` is where to look; the first problem in the text
    wins, except that text longer than 500 characters whose first problem lies past the
    500th character is reported as too long.

    Parameters
    ----------
    text
        The formula, e.g. ``"-delta(yield, 20)"``.

    Returns
    -------
    Node
        The root of the syntax tree. ``Number`` nodes carry their left-to-right ordinal.

    Raises
    ------
    FormulaError
        If the text is empty, malformed, names an unknown field or function, passes the
        wrong number of arguments or a bad window, or exceeds a limit.

    References
    ----------
    .. [1] A. V. Aho, M. S. Lam, R. Sethi, J. D. Ullman, *Compilers: Principles,
       Techniques, and Tools*, 2nd ed., sec. 2.4 (recursive descent).
    """
    too_long = FormulaError(
        f"the formula has {len(text)} characters; the limit is {MAX_CHARACTERS}",
        MAX_CHARACTERS,
    )
    try:
        node = _Parser(text).parse()
    except FormulaError as error:
        if len(text) > MAX_CHARACTERS and error.position >= MAX_CHARACTERS:
            raise too_long from None
        raise
    if len(text) > MAX_CHARACTERS:
        raise too_long
    return node
