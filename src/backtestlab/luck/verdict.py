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


_EXTRA_DIGITS = 6
"""How many decimals beyond the usual a number may get to show which side of a limit it is."""


def _number(x: float) -> str:
    return "undefined" if math.isnan(x) else f"{x:.2f}"


def _fixed(x: float, decimals: int, *, percent: bool) -> str:
    return f"{x:.{decimals}%}" if percent else f"{x:.{decimals}f}"


def _decimals(x: float, limit: float, usual: int, *, percent: bool = False) -> int | None:
    """Return the fewest decimals, from ``usual`` up, at which ``x`` and ``limit`` print apart.

    Rounding is monotone, so printed apart means printed on the right side of the limit.
    ``usual`` when ``x == limit``; ``None`` when ``usual + 6`` decimals are not enough.
    """
    if x == limit:
        return usual
    for decimals in range(usual, usual + _EXTRA_DIGITS + 1):
        a, b = (_fixed(v, decimals, percent=percent) for v in (x, limit))
        if float(a.rstrip("%")) != float(b.rstrip("%")):
            return decimals
    return None


def _show(x: float, decimals: int | None, *, percent: bool = False) -> str:
    """Print ``x`` with ``decimals``; with ``None``, exactly (``repr``, a fraction not a %)."""
    if decimals is None:
        return repr(x)
    return _fixed(x, decimals, percent=percent)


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
    ``deflated.deflated`` is False the p is taken against a benchmark of 0, and the text
    calls it "p (not deflated)" and says the Sharpe is not deflated.

    The text never contradicts the rule: an undefined input is said to be undefined and
    the check to fail, without a comparison; a number beside its limit gets as many
    decimals as it needs to print on its side of the limit (0.1009 is "0.101, above the
    limit 0.100"; a share of 0.896 is "89.6%, below the 90.0% needed"). The verdict says
    how unlikely the result is under luck and nothing about whether it will pay.

    References
    ----------
    .. [1] Bailey and Lopez de Prado (2014), *Journal of Portfolio Management* 40(5),
       94-107.
    """
    sharpe_in = in_sample_sharpe
    if math.isnan(sharpe_in):
        reason = "the in-sample Sharpe is undefined"
        return Verdict(NO_EDGE, (reason,), f"{reason}, so there is no in-sample edge.")
    if sharpe_in <= 0.0:
        shown = _show(sharpe_in, _decimals(sharpe_in, 0.0, 2))
        reason = f"the in-sample Sharpe is {shown}, not above 0"
        return Verdict(NO_EDGE, (reason,), f"{reason}, so there is no in-sample edge.")

    checks = (
        _p_check(deflated),
        _share_check(share_out_of_sample),
        _ratio_check(sharpe_in, out_of_sample_sharpe),
    )
    reasons = tuple(reason for reason, _ in checks if reason)
    label = LUCK if reasons else NOT_LUCK
    tries, beat, moved = (text for _, text in checks)
    sentence = f"{beat}; {tries}; {moved}, so {_ending(label)}."
    return Verdict(label, reasons, sentence)


def _p_check(deflated: DeflatedSharpe) -> tuple[str, str]:
    """Return the p check's reason ("" if it passes) and the sentence's part about tries."""
    p, name = deflated.p_value, ("deflated p" if deflated.deflated else "p (not deflated)")
    digits: int | None = 2
    reason = ""
    if math.isnan(p):
        reason = f"{name} is undefined, so this check fails"
    elif p > P_VALUE_MAX:
        digits = _decimals(p, P_VALUE_MAX, 2)
        reason = f"{name} = {_show(p, digits)}, above the limit {_show(P_VALUE_MAX, digits)}"
    p_text = "p undefined" if math.isnan(p) else f"p = {_show(p, digits)}"
    if deflated.deflated:
        return reason, (
            f"after your {deflated.trials} tries the deflated Sharpe is "
            f"{_number(deflated.excess_sharpe)} ({p_text})"
        )
    return reason, f"the Sharpe is not deflated, as no earlier tries were counted ({p_text})"


def _share_check(share: float) -> tuple[str, str]:
    """Return the random-strategy check's reason ("" if it passes) and its sentence part."""
    if math.isnan(share):
        return (
            "the share of random strategies beaten out of sample is undefined, so this check fails",
            "the share of random strategies beaten is undefined",
        )
    digits: int | None = 0
    reason = ""
    if share < RANDOM_SHARE_MIN:
        digits = _decimals(share, RANDOM_SHARE_MIN, 0, percent=True)
        reason = (
            f"beat {_show(share, digits, percent=True)} of random strategies out of "
            f"sample, below the {_show(RANDOM_SHARE_MIN, digits, percent=True)} needed"
        )
    return reason, f"beat {_show(share, digits, percent=True)} of random strategies"


def _ratio_check(sharpe_in: float, out: float) -> tuple[str, str]:
    """Return the out-of-sample check's reason ("" if it passes) and its sentence part."""
    if math.isnan(out):
        return (
            "the out-of-sample Sharpe is undefined, so this check fails",
            f"the out-of-sample Sharpe is undefined (in-sample {_number(sharpe_in)})",
        )
    third = sharpe_in * OUT_OF_SAMPLE_RATIO_MIN
    digits: int | None = 2
    reason = ""
    if out < third:
        digits = _decimals(out, third, 2)
        reason = (
            f"out-of-sample Sharpe {_show(out, digits)} is below a third of the in-sample "
            f"{_show(sharpe_in, digits)} ({_show(third, digits)})"
        )
    verb = "fell" if out < sharpe_in else "went"
    return reason, (f"{verb} from {_show(sharpe_in, digits)} to {_show(out, digits)} out of sample")


def _ending(label: Label) -> str:
    return "this looks like luck" if label == LUCK else "these tests don't point to luck"
