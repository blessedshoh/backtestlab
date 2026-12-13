"""``luck_report`` on the bundled history: every field filled, deterministic, limits."""

from datetime import date
from typing import cast

import numpy as np
import pytest

from backtestlab import Attempts, BacktestSettings, bundled_history, luck_report
from backtestlab.luck.report import LuckReport
from backtestlab.luck.verdict import verdict

TENORS = ("2 Yr", "5 Yr", "10 Yr")


def settings(formula: str, split: date) -> BacktestSettings:
    return BacktestSettings(
        formula=formula, tenors=TENORS, hedge="parallel", cost_bp=0.5, split=split
    )


SPLIT = date(2010, 1, 1)


@pytest.fixture(scope="module")
def positive() -> LuckReport:
    """Return the report of a formula with a positive in-sample Sharpe (about 0.29)."""
    return luck_report(
        bundled_history(),
        settings("-delta(yield, 250)", SPLIT),
        Attempts(3, (0.4, -0.1, 0.2)),
        n_bootstrap=200,
        n_random=200,
    )


def test_positive_in_sample_reaches_the_checks(positive: LuckReport) -> None:
    assert positive.metrics.in_sample.sharpe > 0.0
    assert positive.metrics.in_sample.sharpe == pytest.approx(0.294, abs=0.01)
    assert positive.verdict.label != "no in-sample edge"


def test_verdict_is_fed_the_out_of_sample_numbers(positive: LuckReport) -> None:
    """luck_report's verdict is verdict() of the report's own fields, out-of-sample ones."""
    expected = verdict(
        positive.metrics.in_sample.sharpe,
        positive.metrics.out_of_sample.sharpe,
        positive.random.share_out_of_sample,
        positive.deflated,
    )
    assert positive.verdict == expected
    # Feeding in-sample numbers instead would be a different verdict: the wiring matters.
    swapped = verdict(
        positive.metrics.in_sample.sharpe,
        positive.metrics.in_sample.sharpe,
        positive.random.share_in_sample,
        positive.deflated,
    )
    assert swapped != expected


@pytest.mark.parametrize("which", ["report", "positive"])
def test_bootstrap_bands_sit_on_their_side_of_the_split(
    which: str, request: pytest.FixtureRequest
) -> None:
    """Bootstrap periods are (in-sample, out-of-sample, full): band days before, after, both."""
    luck = cast("LuckReport", request.getfixturevalue(which))
    in_sample, out_of_sample, full = (b.band_days for b in luck.bootstrap)
    assert in_sample
    assert out_of_sample
    assert all(day < SPLIT for day in in_sample)
    assert all(day >= SPLIT for day in out_of_sample)
    assert full[0] < SPLIT <= full[-1]


@pytest.fixture(scope="module")
def report() -> LuckReport:
    return luck_report(
        bundled_history(),
        settings("-delta(yield, 20)", date(2010, 1, 1)),
        Attempts(3, (0.4, -0.1, 0.2)),
        n_bootstrap=200,
        n_random=200,
    )


def test_report_on_bundled_history(report: LuckReport) -> None:
    assert len(report.bootstrap) == 3
    assert all(b.n_paths == 200 and b.reason == "" for b in report.bootstrap)
    assert report.random.n_shifts == 200
    assert not np.isnan(report.random.share_in_sample)
    assert not np.isnan(report.random.share_out_of_sample)
    assert report.deflated.trials == 4
    assert report.deflated.deflated
    assert len(report.sensitivity.lines) == 1
    assert report.verdict.label in {
        "no in-sample edge",
        "looks like luck",
        "these tests don't point to luck",
    }
    assert report.verdict.sentence
    assert report.seed == 0
    assert report.metrics.in_sample.sharpe == pytest.approx(report.deflated.sharpe)


def test_bit_identical_with_the_same_seed(report: LuckReport) -> None:
    again = luck_report(
        bundled_history(),
        settings("-delta(yield, 20)", date(2010, 1, 1)),
        Attempts(3, (0.4, -0.1, 0.2)),
        n_bootstrap=200,
        n_random=200,
    )
    for a, b in zip(report.bootstrap, again.bootstrap, strict=True):
        assert a.mean_block == b.mean_block
        np.testing.assert_array_equal(a.band, b.band)
        assert a.sharpe == b.sharpe
    np.testing.assert_array_equal(report.random.sharpes_in_sample, again.random.sharpes_in_sample)
    np.testing.assert_array_equal(
        report.random.sharpes_out_of_sample, again.random.sharpes_out_of_sample
    )
    assert report.deflated == again.deflated
    assert report.verdict == again.verdict


def test_a_different_seed_changes_the_random_draws(report: LuckReport) -> None:
    other = luck_report(
        bundled_history(),
        settings("-delta(yield, 20)", date(2010, 1, 1)),
        Attempts(3, (0.4, -0.1, 0.2)),
        n_bootstrap=200,
        n_random=200,
        seed=1,
    )
    assert other.seed == 1
    assert not np.array_equal(report.random.sharpes_in_sample, other.random.sharpes_in_sample)


def test_never_live_in_sample() -> None:
    """A 2520-day mean is still warming up in 1995: no in-sample days, no exception."""
    r = luck_report(
        bundled_history(),
        settings("ts_mean(yield, 2520)", date(1995, 1, 1)),
        Attempts(0, ()),
        n_bootstrap=5,
        n_random=5,
    )
    assert r.verdict.label == "no in-sample edge"
    assert np.isnan(r.deflated.sharpe)
    assert np.isnan(r.random.share_in_sample)
    assert r.bootstrap[0].n_paths == 0


@pytest.mark.parametrize("bad", [0, 1001, 2.0, True])
@pytest.mark.parametrize("which", ["n_bootstrap", "n_random"])
def test_limits(which: str, bad: object) -> None:
    count = cast("int", bad)
    n_bootstrap = count if which == "n_bootstrap" else 5
    n_random = count if which == "n_random" else 5
    with pytest.raises(ValueError, match=rf"{which}.*{bad!r}"):
        luck_report(
            bundled_history(),
            settings("-delta(yield, 20)", date(2010, 1, 1)),
            Attempts(0, ()),
            n_bootstrap=n_bootstrap,
            n_random=n_random,
        )
