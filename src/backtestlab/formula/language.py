"""The formula language's vocabulary: every field and operator, in one place.

The parser checks names and argument kinds against these two tuples, the evaluator
implements them, and the plain-English renderer reads each field's ``description`` and
each operator's ``words`` template. A new field or operator is one entry here.

References
----------
.. [1] Kakushadze, Z. (2016), "101 Formulaic Alphas", *Wilmott* 2016(84): formula
   signals built from time-series operators (``ts_rank``, ``delta``, ``delay``, ...) and
   cross-sectional ones (``rank``): the naming and the split followed here.
"""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class Field:
    """A named per-maturity, per-day input that a formula may read.

    Parameters
    ----------
    name
        Lowercase identifier used in formulas.
    description
        Noun phrase for the plain-English renderer, such as ``"the yield"``.
    example
        A formula that uses the field.
    unit
        Unit of the values, for display.
    lookback
        The history the field needs before its first value, in words for the guide:
        ``"none"``, ``"1 day"`` or ``"250 days (the factor fit)"``.
    """

    name: str
    description: str
    example: str
    unit: str
    lookback: str


@dataclass(frozen=True, slots=True)
class Operator:
    """A function a formula may call.

    Parameters
    ----------
    name
        Lowercase identifier used in formulas.
    args
        The kind of each argument: ``"series"`` is any expression, ``"window"`` is an
        integer literal from 1 to 2520.
    kind
        ``"elementwise"`` acts on each maturity and day separately, ``"time"`` looks back
        along one maturity's history, ``"cross"`` compares maturities on the same day.
    description
        One sentence on what it computes.
    example
        A formula that uses the operator.
    words
        Plain-English template. ``{i}`` is replaced by the wording of argument ``i``,
        for instance ``"the {1}-day average of {0}"``.
    singular
        The template for a window of 1, where ``words`` would read "1 days"; empty when
        ``words`` reads right for 1 too (``"the 1-day average of {0}"``).
    """

    name: str
    args: tuple[Literal["series", "window"], ...]
    kind: Literal["elementwise", "time", "cross"]
    description: str
    example: str
    words: str
    singular: str = ""


_NONE = "none"
_FACTOR_FIT = "250 days (the factor fit)"

FIELDS: tuple[Field, ...] = (
    Field("yield", "the yield", "-delta(yield, 20)", "percent", _NONE),
    Field(
        "returns",
        "the return over cash since the previous close",
        "-ts_mean(returns, 5)",
        "percent",
        "1 day",
    ),
    Field("carry", "the carry", "rank(carry)", "percent", _NONE),
    Field("rolldown", "the roll-down", "rank(rolldown)", "percent", _NONE),
    Field("maturity", "the maturity", "-log(maturity)", "years", _NONE),
    Field("y3m", "the 3-month yield", "yield - y3m", "percent", _NONE),
    Field("y2", "the 2-year yield", "yield - y2", "percent", _NONE),
    Field("y5", "the 5-year yield", "yield - y5", "percent", _NONE),
    Field("y10", "the 10-year yield", "y10 - yield", "percent", _NONE),
    Field("level", "the level factor", "-level", "bp", _FACTOR_FIT),
    Field("slope", "the slope factor", "-slope * maturity", "bp", _FACTOR_FIT),
    Field("curvature", "the curvature factor", "-curvature", "bp", _FACTOR_FIT),
)

OPERATORS: tuple[Operator, ...] = (
    Operator(
        "abs",
        ("series",),
        "elementwise",
        "Absolute value.",
        "abs(slope)",
        "the absolute value of {0}",
    ),
    Operator(
        "sign",
        ("series",),
        "elementwise",
        "-1, 0 or 1 by the sign.",
        "sign(carry)",
        "the sign of {0} (plus one, zero or minus one)",
    ),
    Operator(
        "log",
        ("series",),
        "elementwise",
        "Natural logarithm.",
        "log(maturity)",
        "the natural log of {0}",
    ),
    Operator(
        "min",
        ("series", "series"),
        "elementwise",
        "The smaller of two values.",
        "min(carry, rolldown)",
        "the smaller of {0} and {1}",
    ),
    Operator(
        "max",
        ("series", "series"),
        "elementwise",
        "The larger of two values.",
        "max(carry, rolldown)",
        "the larger of {0} and {1}",
    ),
    Operator(
        "if",
        ("series", "series", "series"),
        "elementwise",
        "The second value where the condition holds, otherwise the third.",
        "if(yield > y3m, 1, -1)",
        "{1} where {0}, otherwise {2}",
    ),
    Operator(
        "delay",
        ("series", "window"),
        "time",
        "The value some days ago.",
        "delay(yield, 5)",
        "{0} as it was {1} days ago",
        "{0} as it was 1 day ago",
    ),
    Operator(
        "delta",
        ("series", "window"),
        "time",
        "Today's value minus the value some days ago.",
        "delta(yield, 20)",
        "the change in {0} over the last {1} days",
        "the change in {0} over the last day",
    ),
    Operator(
        "ts_mean",
        ("series", "window"),
        "time",
        "Average over a trailing window.",
        "ts_mean(returns, 20)",
        "the {1}-day average of {0}",
    ),
    Operator(
        "ts_std",
        ("series", "window"),
        "time",
        "Standard deviation over a trailing window.",
        "ts_std(yield, 60)",
        "the {1}-day standard deviation of {0}",
    ),
    Operator(
        "ts_zscore",
        ("series", "window"),
        "time",
        "Today's value in standard deviations from its trailing average.",
        "ts_zscore(yield, 60)",
        "{0} measured in standard deviations from its {1}-day average",
    ),
    Operator(
        "ts_rank",
        ("series", "window"),
        "time",
        "Where today's value sits among the trailing window, from 0 to 1.",
        "ts_rank(yield, 120)",
        "where {0} stands within its last {1} days, from 0 to 1",
        "where {0} stands within its last day, from 0 to 1",
    ),
    Operator(
        "ts_sum",
        ("series", "window"),
        "time",
        "Sum over a trailing window.",
        "ts_sum(returns, 5)",
        "the {1}-day sum of {0}",
    ),
    Operator(
        "rank",
        ("series",),
        "cross",
        "Rank across maturities on the same day, from 0 to 1.",
        "rank(carry)",
        "the rank of {0} across maturities, from 0 to 1",
    ),
    Operator(
        "zscore",
        ("series",),
        "cross",
        "Standard deviations from the cross-maturity average.",
        "zscore(carry)",
        "{0} measured in standard deviations from the average across maturities",
    ),
    Operator(
        "demean",
        ("series",),
        "cross",
        "Minus the cross-maturity average.",
        "demean(yield)",
        "{0} minus its average across maturities",
    ),
)
