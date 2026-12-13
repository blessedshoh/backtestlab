"""The verdict, on hand-built inputs: each threshold, each single failure, the wording."""

import itertools
import math
import re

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
        ((1.0, 0.25, 0.95, deflated(0.02)), "out-of-sample Sharpe 0.25 is below a third"),
        ((1.0, 0.8, 0.95, deflated(NAN)), "deflated p is undefined, so this check fails"),
        (
            (1.0, 0.8, NAN, deflated(0.02)),
            "share of random strategies beaten out of sample is undefined, so this check fails",
        ),
        (
            (1.0, NAN, 0.95, deflated(0.02)),
            "out-of-sample Sharpe is undefined, so this check fails",
        ),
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


@pytest.mark.parametrize(
    "args",
    [
        (1.0, 0.8, 0.95, deflated(NAN)),
        (1.0, 0.8, NAN, deflated(0.02)),
        (1.0, NAN, 0.95, deflated(0.02)),
        (1.0, NAN, NAN, deflated(NAN)),
    ],
)
def test_undefined_inputs_claim_no_comparison(
    args: tuple[float, float, float, DeflatedSharpe],
) -> None:
    """An undefined input is said to be undefined; no limit is said to be crossed."""
    v = verdict(*args)
    assert v.label == "looks like luck"
    for reason in v.reasons:
        assert reason.endswith("is undefined, so this check fails")
        for claim in ("above", "below", "beat ", "limit", "needed"):
            assert claim not in reason
    assert "= undefined" not in v.sentence
    assert "an undefined share" not in v.sentence


def test_undefined_in_sample_is_not_compared_with_zero() -> None:
    v = verdict(NAN, 0.5, 0.95, deflated(0.02))
    assert v.reasons == ("the in-sample Sharpe is undefined",)
    assert v.sentence == "the in-sample Sharpe is undefined, so there is no in-sample edge."


def test_slightly_negative_in_sample_is_shown_below_zero() -> None:
    assert verdict(-0.001, 0.5, 0.95, deflated(0.02)).reasons == (
        "the in-sample Sharpe is -0.001, not above 0",
    )


# A number beside its limit gets the decimals it needs to print on its side of the limit
# (worked by hand: 0.1009 is 0.10 at 2 decimals, 0.101 at 3; 0.896 is 90% at 0, 89.6% at 1;
# 1/3 of 1.0 is 0.3333..., so 0.333 needs 4 decimals: 0.3330 against 0.3333).
@pytest.mark.parametrize(
    ("args", "reason", "in_sentence"),
    [
        (
            (1.0, 0.8, 0.95, deflated(0.1009)),
            "deflated p = 0.101, above the limit 0.100",
            "p = 0.101",
        ),
        (
            (1.0, 0.8, 0.95, deflated(0.10000001)),
            "deflated p = 0.10000001, above the limit 0.10000000",
            "p = 0.10000001",
        ),
        (
            (1.0, 0.8, 0.95, deflated(math.nextafter(0.1, 1.0))),
            "deflated p = 0.10000000000000002, above the limit 0.1",
            "p = 0.10000000000000002",
        ),
        (
            (1.0, 0.8, 0.896, deflated(0.02)),
            "beat 89.6% of random strategies out of sample, below the 90.0% needed",
            "beat 89.6% of random strategies",
        ),
        (
            (1.0, 0.8, 0.8999, deflated(0.02)),
            "beat 89.99% of random strategies out of sample, below the 90.00% needed",
            "beat 89.99% of random strategies",
        ),
        (
            (1.0, 0.333, 0.95, deflated(0.02)),
            "out-of-sample Sharpe 0.3330 is below a third of the in-sample 1.0000 (0.3333)",
            "fell from 1.0000 to 0.3330 out of sample",
        ),
    ],
)
def test_rounding_never_contradicts_the_rule(
    args: tuple[float, float, float, DeflatedSharpe], reason: str, in_sentence: str
) -> None:
    v = verdict(*args)
    assert v.reasons == (reason,)
    assert in_sentence in v.sentence


def test_just_under_the_share_limit_is_shown_exactly() -> None:
    share = math.nextafter(0.9, 0.0)
    v = verdict(1.0, 0.8, share, deflated(0.02))
    assert v.reasons == (
        f"beat {share!r} of random strategies out of sample, below the 0.9 needed",
    )


@pytest.mark.parametrize(
    "args",
    [
        (1.0, 0.8, 0.95, deflated(0.10)),  # p exactly at the limit passes
        (1.0, 0.8, 0.90, deflated(0.02)),  # share exactly at the limit passes
        (0.9, 0.3, 0.95, deflated(0.02)),  # out exactly a third of in passes
        (1.0, 0.8, 0.95, deflated(0.0951)),  # p prints as 0.10, which is within the limit
        (1.0, 0.8, 0.9049, deflated(0.02)),  # share prints as 90%, which meets the limit
    ],
)
def test_boundary_values_pass_and_print_within_the_limit(
    args: tuple[float, float, float, DeflatedSharpe],
) -> None:
    v = verdict(*args)
    assert v.label == "these tests don't point to luck"
    assert v.reasons == ()
    if (shown := re.search(r"p = ([0-9.]+)", v.sentence)) is not None:
        assert float(shown.group(1)) <= P_VALUE_MAX
    if (shown := re.search(r"beat ([0-9.]+)%", v.sentence)) is not None:
        assert float(shown.group(1)) >= 100 * RANDOM_SHARE_MIN


def test_shown_numbers_sit_on_the_side_the_rule_says() -> None:
    """Over values near each limit, every failing number prints beyond its printed limit."""
    for step in (1e-17, 1e-12, 1e-6, 1e-4, 1e-3, 4e-3, 9e-3):
        p = math.nextafter(0.1, 1.0) if step == 1e-17 else 0.1 + step
        (reason,) = verdict(1.0, 0.8, 0.95, deflated(p)).reasons
        found = re.fullmatch(r"deflated p = ([0-9.]+), above the limit ([0-9.]+)", reason)
        assert found is not None, reason
        assert float(found.group(1)) > float(found.group(2))
        share = math.nextafter(0.9, 0.0) if step == 1e-17 else 0.9 - step
        (reason,) = verdict(1.0, 0.8, share, deflated(0.02)).reasons
        found = re.fullmatch(
            r"beat ([0-9.e-]+)(%?) of random strategies out of sample, "
            r"below the ([0-9.]+)%? needed",
            reason,
        )
        assert found is not None, reason
        assert float(found.group(1)) < float(found.group(3))


def test_not_deflated_never_says_deflated_p() -> None:
    v = verdict(1.0, 0.8, 0.95, deflated(0.15, is_deflated=False))
    assert v.reasons == ("p (not deflated) = 0.15, above the limit 0.10",)
    text = " ".join((*v.reasons, v.sentence))
    assert "deflated p" not in text
    assert "deflated Sharpe" not in text
    assert "the Sharpe is not deflated, as no earlier tries were counted (p = 0.15)" in v.sentence


def test_deflated_says_deflated_p() -> None:
    v = verdict(1.0, 0.8, 0.95, deflated(0.15))
    assert v.reasons == ("deflated p = 0.15, above the limit 0.10",)
    assert "after your 14 tries the deflated Sharpe is 0.30 (p = 0.15)" in v.sentence
