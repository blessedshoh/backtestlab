"""Attempts, the deflated Sharpe of a P/L series, and its behaviour on noise and signal."""

import math
from typing import cast

import numpy as np
import pytest
from scipy import stats

from backtestlab.luck.deflated import (
    Attempts,
    deflated_sharpe,
    expected_max_sharpe,
    probabilistic_sharpe,
)

DAILY = math.sqrt(252)


@pytest.mark.parametrize(
    ("count", "sharpes", "text"),
    [
        (0.5, (), "0.5"),
        (True, (), "True"),
        ("3", (), "'3'"),
        (-2, (), "-2"),
        (3, (0.5, math.nan), "nan"),
        (3, (math.inf,), "inf"),
        (2, (0.1, 0.2, 0.3), "3 Sharpes for only 2"),
        (5000, (0.1,) * 1001, "1001"),
    ],
)
def test_attempts_validation(count: object, sharpes: tuple[float, ...], text: str) -> None:
    with pytest.raises(ValueError, match=text):
        Attempts(cast("int", count), sharpes)  # a browser can send any JSON value


def test_fewer_than_two_sharpes_is_not_deflated() -> None:
    pnl = np.random.default_rng(0).normal(0.05, 1.0, 1000)
    result = deflated_sharpe(pnl, Attempts(0, ()))
    assert not result.deflated
    assert result.benchmark == 0.0
    assert result.trials == 1
    assert result.reason
    one = deflated_sharpe(pnl, Attempts(4, (0.3,)))
    assert not one.deflated
    assert one.trials == 5


def test_undefined_sharpe_gives_nan() -> None:
    result = deflated_sharpe(np.zeros(100), Attempts(3, (0.1, 0.2, 0.3)))
    assert result.trials == 4
    assert math.isnan(result.sharpe)
    assert math.isnan(result.p_value)
    assert result.reason


def test_fields_are_consistent() -> None:
    rng = np.random.default_rng(3)
    pnl = rng.normal(0.1, 1.0, 2000)
    attempts = Attempts(10, (0.2, 1.0, -0.4, 0.6))
    result = deflated_sharpe(pnl, attempts)
    sharpe = float(pnl.mean() / pnl.std(ddof=1)) * DAILY
    variance = float(np.var([*attempts.sharpes, sharpe], ddof=1)) / 252
    bench = expected_max_sharpe(11, variance) * DAILY
    assert result.deflated
    assert result.trials == 11
    assert result.sharpe == pytest.approx(sharpe)
    assert result.benchmark == pytest.approx(bench)
    assert result.excess_sharpe == pytest.approx(sharpe - bench)
    assert result.probability + result.p_value == pytest.approx(1.0)
    expected = probabilistic_sharpe(
        sharpe / DAILY,
        bench / DAILY,
        2000,
        float(stats.skew(pnl)),
        float(stats.kurtosis(pnl, fisher=False)),
    )
    assert result.probability == pytest.approx(expected)


def test_noise_is_rarely_called_skill() -> None:
    """The best of 10 noise strategies rarely gets DSR > 0.95.

    The DSR compares the best Sharpe with the *expected* maximum of N tries, not its 95%
    quantile. With known V = 1/T the best Sharpe is sqrt(V) * M, M the maximum of N standard
    normals, and DSR > 0.95 needs M > e + z95, e = (1-g)Phi^-1(1-1/N) + g Phi^-1(1-1/(N*E)).
    So the rate is 1 - Phi(e + z95)^N, about 0.0064 for N = 10 (binomial sd about 0.0025
    over 1,000 runs). With V estimated from the 10 Sharpes (the plan's recipe) the best
    Sharpe also inflates V, so the rate is lower still.
    """
    trials, days, runs = 10, 1000, 1000
    gamma = float(np.euler_gamma)
    e = (1 - gamma) * stats.norm.ppf(1 - 1 / trials) + gamma * stats.norm.ppf(
        1 - 1 / (trials * math.e)
    )
    closed_form = 1 - float(stats.norm.cdf(e + stats.norm.ppf(0.95))) ** trials
    assert closed_form == pytest.approx(0.0064, abs=5e-4)

    rng = np.random.default_rng(0)
    known = sampled = 0
    for _ in range(runs):
        series = rng.standard_normal((trials, days))
        sharpes = series.mean(axis=1) / series.std(axis=1, ddof=1)
        best = int(np.argmax(sharpes))
        skew = float(stats.skew(series[best]))
        kurtosis = float(stats.kurtosis(series[best], fisher=False))
        for variance, is_known in ((1 / days, True), (float(np.var(sharpes, ddof=1)), False)):
            benchmark = expected_max_sharpe(trials, variance)
            dsr = probabilistic_sharpe(float(sharpes[best]), benchmark, days, skew, kurtosis)
            if dsr > 0.95:
                known += is_known
                sampled += not is_known
    assert 0.001 <= known / runs <= 0.016, known / runs
    assert sampled / runs <= 0.05, sampled / runs


def test_planted_signal_is_detected() -> None:
    # The 0.99 bar holds for about 92% of seeds (median DSR 0.9999): a change in RNG draw
    # order may need a re-check.
    rng = np.random.default_rng(0)
    days = 20 * 252
    pnl = rng.normal(2.0 / DAILY, 1.0, days)  # annual Sharpe about 2 (unit daily volatility)
    attempts = Attempts(10, tuple(float(s) for s in rng.normal(0.0, 0.5, 10)))
    assert deflated_sharpe(pnl, attempts).probability > 0.99
