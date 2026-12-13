"""The formula guide's worked examples and tutorial steps, as data.

They live in the library so its tests run every one on the bundled history; the website
holds only their prose, keyed by ``id``. Positions are in DV01: a positive position gains
when that maturity's yield falls, so each ``bet`` below reads the formula's sign that way.
The butterfly's curvature factor loads positively on the 5-year (belly yields up against
the wings), so a high curvature score is a belly that is cheap; the formula holds the
belly long then, betting it falls back.

References
----------
.. [1] Litterman, R. and Scheinkman, J. (1991), "Common Factors Affecting Bond Returns",
   *Journal of Fixed Income* 1(1), 54-61 (level, slope and curvature as the three factors).
"""

from dataclasses import dataclass
from typing import Literal

from backtestlab.hedge import HedgeMode


@dataclass(frozen=True, slots=True)
class Example:
    """A formula the guide's example menu offers, with its settings and its one-sentence bet."""

    id: str
    title: str
    formula: str
    tenors: tuple[str, ...]
    hedge: HedgeMode
    bet: str


@dataclass(frozen=True, slots=True)
class TutorialStep:
    """One step of the guide's tutorial: the settings it runs."""

    id: str
    formula: str
    tenors: tuple[str, ...]
    hedge: HedgeMode
    delay: Literal[0, 1]


_THREE = ("2 Yr", "5 Yr", "10 Yr")

EXAMPLES: tuple[Example, ...] = (
    Example(
        "trend-10y",
        "Trend in the 10-year",
        "-delta(yield, 60)",
        ("10 Yr",),
        "none",
        "Long the 10-year after its yield has fallen over the last three months, "
        "short after it has risen.",
    ),
    Example(
        "carry-roll",
        "Carry and roll-down",
        "rank(carry + rolldown)",
        _THREE,
        "parallel",
        "Long the maturities that earn the most from carry and roll-down, "
        "short those that earn the least, DV01-neutral.",
    ),
    Example(
        "curve-2s10s",
        "2s10s curve spread",
        "if(maturity > 5, 1, -1) * ts_zscore(y10 - y2, 250)",
        ("2 Yr", "10 Yr"),
        "parallel",
        "When the 2s10s spread is wide against its last year, a DV01-neutral flattener "
        "betting it narrows; the reverse when it is narrow.",
    ),
    Example(
        "butterfly",
        "Butterfly",
        "ts_zscore(curvature, 250) * if(maturity == 5, 2, -1)",
        _THREE,
        "parallel_slope",
        "When curvature is high against its last year, a belly-against-wings butterfly, "
        "hedged against level and slope, betting it falls back.",
    ),
)

TUTORIAL: tuple[TutorialStep, ...] = (
    TutorialStep("long", "1", _THREE, "none", 1),
    TutorialStep("short", "-1", _THREE, "none", 1),
    TutorialStep("trend", "-delta(yield, 20)", ("10 Yr",), "none", 1),
    TutorialStep("revert", "ts_zscore(yield, 250)", ("10 Yr",), "none", 1),
    TutorialStep("compare", "rank(carry + rolldown)", _THREE, "none", 1),
    TutorialStep("hedge", "rank(carry + rolldown)", _THREE, "parallel", 1),
    TutorialStep("delay", "-delta(yield, 20)", ("10 Yr",), "none", 0),
)
