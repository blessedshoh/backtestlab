"""The verdict, on hand-built inputs: each threshold, each single failure, the wording."""

import itertools
import math

import pytest

from backtestlab.luck.deflated import DeflatedSharpe
from backtestlab.luck.verdict import (
    OUT_OF_SAMPLE_RATIO_MIN,
    P_VALUE_MAX,
    RANDOM_SHARE_MIN,
    verdict,
)

NAN = math.nan


def deflated(
    p: float, *, trials: int = 14, excess: float = 0.30, is_deflated: bool = True
) -> DeflatedSharpe:
    return DeflatedSharpe(
        trials=trials,
        sharpe=0.9,
        benchmark=0.6,
        excess_sharpe=excess,
        probability=1.0 - p,
        p_value=p,
        deflated=is_deflated,
        reason="",
    )


def test_thresholds_are_the_plan_s() -> None:
    assert (P_VALUE_MAX, RANDOM_SHARE_MIN, OUT_OF_SAMPLE_RATIO_MIN) == (0.10, 0.90, 1 / 3)


def test_all_checks_pass() -> None:
    v = verdict(1.0, 0.8, 0.95, deflated(0.02))
    assert v.label == "these tests don't point to luck"
    assert v.reasons == ()
    assert v.sentence.endswith("so these tests don't point to luck.")


def test_the_limits_themselves_pass() -> None:
    """P = 0.10, share = 0.90 and out = in / 3 are not failures (p > 0.10, share < 0.90)."""
    assert verdict(0.9, 0.3, 0.90, deflated(0.10)).label == "these tests don't point to luck"


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        ((1.0, 0.8, 0.95, deflated(0.11)), "deflated p = 0.11"),
        ((1.0, 0.8, 0.89, deflated(0.02)), "beat 89% of random strategies"),
        ((1.0, 0.33, 0.95, deflated(0.02)), "out-of-sample Sharpe 0.33 is below a third"),
        ((1.0, 0.8, 0.95, deflated(NAN)), "deflated p = undefined"),
        ((1.0, 0.8, NAN, deflated(0.02)), "undefined share of random strategies"),
        ((1.0, NAN, 0.95, deflated(0.02)), "out-of-sample Sharpe undefined"),
    ],
)
def test_each_single_failure_looks_like_luck(
    args: tuple[float, float, float, DeflatedSharpe], needle: str
) -> None:
    v = verdict(*args)
    assert v.label == "looks like luck"
    assert len(v.reasons) == 1
    assert needle in v.reasons[0]
    assert v.sentence.endswith("so this looks like luck.")


def test_failures_add_up() -> None:
    assert len(verdict(1.0, -0.2, 0.5, deflated(0.5)).reasons) == 3


@pytest.mark.parametrize("in_sample", [0.0, -0.4, NAN])
def test_no_in_sample_edge(in_sample: float) -> None:
    v = verdict(in_sample, 5.0, 1.0, deflated(0.0))
    assert v.label == "no in-sample edge"
    assert len(v.reasons) == 1
    assert "no in-sample edge" in v.sentence


def test_sentence_matches_spec_example() -> None:
    v = verdict(0.90, 0.20, 0.71, deflated(0.38, trials=14, excess=0.30))
    assert v.sentence == (
        "beat 71% of random strategies; after your 14 tries the deflated Sharpe is 0.30 "
        "(p = 0.38); fell from 0.90 to 0.20 out of sample, so this looks like luck."
    )


def test_not_deflated_is_said() -> None:
    v = verdict(1.0, 0.8, 0.95, deflated(0.02, is_deflated=False))
    assert "not deflated" in v.sentence


def test_verdict_never_overclaims() -> None:
    values = (-1.0, 0.0, 0.5, 2.0, NAN)
    shares = (0.0, 0.5, 0.9, 1.0, NAN)
    ps = (0.0, 0.1, 0.5, NAN)
    for sharpe_in, sharpe_out, share, p, flag in itertools.product(
        values, values, shares, ps, (True, False)
    ):
        v = verdict(sharpe_in, sharpe_out, share, deflated(p, is_deflated=flag))
        text = " ".join((v.label, *v.reasons, v.sentence)).lower()
        for word in ("profit", "works", "proven", "guarantee"):
            assert word not in text
