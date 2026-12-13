"""A plain verdict from the luck tests: how unlikely is this result under luck, and no more."""

import math
from dataclasses import dataclass
from typing import Literal

from backtestlab.luck.deflated import DeflatedSharpe

P_VALUE_MAX = 0.10
"""The deflated p-value above this is a failed check."""

RANDOM_SHARE_MIN = 0.90
"""The strategy must beat at least this share of random strategies out of sample."""

OUT_OF_SAMPLE_RATIO_MIN = 1 / 3
"""The out-of-sample Sharpe must be at least this fraction of the in-sample one."""

Label = Literal["no in-sample edge", "looks like luck", "these tests don't point to luck"]
NO_EDGE: Label = "no in-sample edge"
LUCK: Label = "looks like luck"
NOT_LUCK: Label = "these tests don't point to luck"


@dataclass(frozen=True, slots=True)
class Verdict:
    """The label, one reason (with its numbers) per failed check, and a one-line sentence."""

    label: Label
    reasons: tuple[str, ...]
    sentence: str


def _number(x: float) -> str:
    return "undefined" if math.isnan(x) else f"{x:.2f}"


def verdict(
    in_sample_sharpe: float,
    out_of_sample_sharpe: float,
    share_out_of_sample: float,
    deflated: DeflatedSharpe,
) -> Verdict:
    r"""Judge the luck tests with fixed thresholds; Sharpes are annualised.

    "no in-sample edge" when :math:`S_{in} \le 0` or is undefined. Otherwise "looks like
    luck" when any check fails, and a check with an undefined input fails:

    - the deflated :math:`p > 0.10` (:data:`P_VALUE_MAX`);
    - the share of random strategies beaten out of sample :math:`< 0.90`
      (:data:`RANDOM_SHARE_MIN`);
    - :math:`S_{out} < S_{in} / 3` (:data:`OUT_OF_SAMPLE_RATIO_MIN`).

    Otherwise "these tests don't point to luck". The deflated p is Bailey and Lopez de
    Prado (2014) [1]_; the thresholds are this library's own conventions, not theirs. When
    ``deflated.deflated`` is False the p is taken against a benchmark of 0 and the sentence
    says the Sharpe is not deflated. The verdict says how unlikely the result is under
    luck and nothing about whether it will pay.

    References
    ----------
    .. [1] Bailey and Lopez de Prado (2014), *Journal of Portfolio Management* 40(5),
       94-107.
    """
    if math.isnan(in_sample_sharpe) or in_sample_sharpe <= 0.0:
        reason = f"the in-sample Sharpe is {_number(in_sample_sharpe)}, not above 0"
        return Verdict(NO_EDGE, (reason,), f"{reason}, so there is no in-sample edge.")

    reasons: list[str] = []
    p = deflated.p_value
    if math.isnan(p) or p > P_VALUE_MAX:
        reasons.append(f"deflated p = {_number(p)}, above the limit {P_VALUE_MAX:.2f}")
    share = share_out_of_sample
    if math.isnan(share) or share < RANDOM_SHARE_MIN:
        reasons.append(
            f"beat {_pct(share)} of random strategies out of sample, "
            f"below the {RANDOM_SHARE_MIN:.0%} needed"
        )
    out = out_of_sample_sharpe
    if math.isnan(out) or out < in_sample_sharpe * OUT_OF_SAMPLE_RATIO_MIN:
        reasons.append(
            f"out-of-sample Sharpe {_number(out)} is below a third of the "
            f"in-sample {_number(in_sample_sharpe)}"
        )
    label = LUCK if reasons else NOT_LUCK
    tries = (
        f"after your {deflated.trials} tries the deflated Sharpe is "
        f"{_number(deflated.excess_sharpe)} (p = {_number(p)})"
        if deflated.deflated
        else f"the Sharpe is not deflated, as too few earlier tries were recorded "
        f"(p = {_number(p)})"
    )
    moved = (
        f"fell from {_number(in_sample_sharpe)} to {_number(out)} out of sample"
        if out < in_sample_sharpe
        else f"went from {_number(in_sample_sharpe)} to {_number(out)} out of sample"
    )
    if math.isnan(out):
        moved = f"the out-of-sample Sharpe is undefined (in-sample {_number(in_sample_sharpe)})"
    sentence = f"beat {_pct(share)} of random strategies; {tries}; {moved}, so {_ending(label)}."
    return Verdict(label, tuple(reasons), sentence)


def _pct(share: float) -> str:
    return "an undefined share" if math.isnan(share) else f"{share:.0%}"


def _ending(label: Label) -> str:
    return "this looks like luck" if label == LUCK else "these tests don't point to luck"
