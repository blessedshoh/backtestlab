"""Attempts, the deflated Sharpe of a P/L series, and its behaviour on noise and signal."""

import math
from fractions import Fraction
from statistics import NormalDist
from typing import cast

import numpy as np
import pytest
from scipy import stats

from backtestlab.luck.deflated import (
    MAX_ABS_SHARPE,
    MAX_COUNT,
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
        # Data a browser can send (JSON null, a string, an object, true) and sizes past
        # the bounds; each must be a ValueError naming the value, never TypeError,
        # OverflowError or an infinite benchmark.
        (None, (), "None"),
        (3, (None,), "None"),
        (3, ("0.5",), "'0.5'"),
        (3, (True,), "True"),
        (3, (np.bool_(1),), "True"),
        (3, {"a": 1}, "dict"),
        (3, "0.5", "str"),
        (3, None, "NoneType"),
        (3, (101.0,), "101.0"),
        (3, (-100.5,), "-100.5"),
        (3, (1e200,), "1e\\+200"),
        (3, (-math.inf,), "-inf"),
        (3, (10**400,), "an integer of 1329 bits"),
        (MAX_COUNT + 1, (), "1000001"),
        (10**400, (), "an integer of 1329 bits"),
    ],
)
def test_attempts_validation(count: object, sharpes: object, text: str) -> None:
    with pytest.raises(ValueError, match=text):
        Attempts(cast("int", count), cast("tuple[float, ...]", sharpes))  # any JSON value


def test_attempts_bounds_themselves_are_allowed() -> None:
    attempts = Attempts(MAX_COUNT, (MAX_ABS_SHARPE, -MAX_ABS_SHARPE))
    assert attempts.sharpes == (100.0, -100.0)


def test_a_list_of_sharpes_is_stored_as_a_tuple_of_floats() -> None:
    """A JSON array arrives as a list; it is kept as a hashable tuple of floats."""
    attempts = Attempts(4, cast("tuple[float, ...]", [1, 0.5, Fraction(1, 4), np.float32(0.5)]))
    assert attempts.sharpes == (1.0, 0.5, 0.25, 0.5)
    assert all(type(s) is float for s in attempts.sharpes)
    assert hash(attempts) == hash(Attempts(4, (1.0, 0.5, 0.25, 0.5)))


def test_large_allowed_count_gives_a_finite_benchmark() -> None:
    """At the largest count the benchmark is finite, from the closed form by hand.

    norm.ppf(1 - 1/N) rounds to ppf(1) = inf once 1/N is below about 1e-16; the upper-tail
    quantile does not. The bracket here uses the standard library's NormalDist, not scipy.
    """
    pnl = np.random.default_rng(1).normal(0.05, 1.0, 1000)
    attempts = Attempts(MAX_COUNT, (0.2, -0.3, 0.5))
    result = deflated_sharpe(pnl, attempts)
    sharpe = float(pnl.mean() / pnl.std(ddof=1)) * DAILY
    variance = float(np.var([0.2, -0.3, 0.5, sharpe], ddof=1)) / 252
    n = MAX_COUNT + 1
    gamma = float(np.euler_gamma)
    inv = NormalDist().inv_cdf
    bracket = (1 - gamma) * inv(1 - 1 / n) + gamma * inv(1 - 1 / (n * math.e))
    assert math.isfinite(result.benchmark)
    assert result.benchmark == pytest.approx(math.sqrt(variance) * bracket * DAILY, rel=1e-9)


@pytest.mark.parametrize("trials", [10**17, 10**100])
def test_expected_max_stays_finite_for_huge_trials(trials: int) -> None:
    """For N = 10**17 the bracket is near Phi^-1(1 - 1e-17) = 8.5; 1 - 1/N itself is 1.0."""
    assert 1 - 1 / trials == 1.0
    value = expected_max_sharpe(trials, 1.0)
    assert math.isfinite(value)
    assert value > 8.0


def test_expected_max_rejects_trials_too_large_for_a_float() -> None:
    with pytest.raises(ValueError, match="trials is too large"):
        expected_max_sharpe(10**400, 1.0)


def test_fewer_than_two_sharpes_is_not_deflated() -> None:
    """With no earlier tries (count 0) N = 1: the benchmark is 0 and nothing is deflated."""
    pnl = np.random.default_rng(0).normal(0.05, 1.0, 1000)
    result = deflated_sharpe(pnl, Attempts(0, ()))
    assert not result.deflated
    assert result.benchmark == 0.0
    assert result.trials == 1
    assert "not deflated" in result.reason


@pytest.mark.parametrize("sharpes", [(), (0.3,)])
def test_unrecorded_tries_deflate_with_noise_variance(sharpes: tuple[float, ...]) -> None:
    """Ruling R16: 5 earlier tries, fewer than 2 Sharpes recorded: V = 1/T, N = 6.

    By hand from the closed form, with T = 1000 in-sample days:
    SR_0 = sqrt(1/T) * ((1 - g) Phi^-1(1 - 1/6) + g Phi^-1(1 - 1/(6e))), g the
    Euler-Mascheroni constant; 1/(6e) = 0.06131, Phi^-1(5/6) = 0.9674 and
    Phi^-1(0.93869) = 1.5438, so the bracket is 0.4228 * 0.9674 + 0.5772 * 1.5438 = 1.3001
    and the annual benchmark is 1.3001 * sqrt(252 / 1000) = 0.6527.
    """
    days = 1000
    pnl = np.random.default_rng(0).normal(0.05, 1.0, days)
    result = deflated_sharpe(pnl, Attempts(5, sharpes))
    gamma = 0.5772156649015329
    inv = NormalDist().inv_cdf
    bracket = (1 - gamma) * inv(1 - 1 / 6) + gamma * inv(1 - 1 / (6 * math.e))
    assert bracket == pytest.approx(1.3001, abs=1e-4)
    assert result.deflated
    assert result.trials == 6
    assert result.benchmark == pytest.approx(bracket * math.sqrt(252 / days), rel=1e-12)
    assert result.benchmark == pytest.approx(0.6527, abs=1e-4)
    assert result.excess_sharpe == pytest.approx(result.sharpe - result.benchmark)
    assert "fewer than 2 earlier Sharpes" in result.reason
    assert "assumed from noise" in result.reason
    assert "T = 1000" in result.reason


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
