"""The Politis-White block length and the bootstrap of one period's live P/L.

Expected values come from closed forms (the AR(1) block length, the mean and variance of a
resampled mean, normal percentiles) and from properties (month-end band days, determinism).
"""

import math
from datetime import date, timedelta
from statistics import NormalDist

import numpy as np
import pytest
from numpy.typing import NDArray

# Functions from the submodule itself: ``backtestlab.luck.bootstrap`` names the function in
# the package namespace, so the module is never taken from ``backtestlab.luck``.
from backtestlab.luck.bootstrap import bootstrap, optimal_block_length, stationary_indices

Array = NDArray[np.float64]


def business_days(start: date, count: int) -> tuple[date, ...]:
    days: list[date] = []
    day = start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return tuple(days)


def ar1(phi: float, n: int, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal(n + 500)
    x = np.zeros(n + 500)
    for t in range(1, n + 500):
        x[t] = phi * x[t - 1] + shocks[t]
    return x[500:]


def test_block_length_ar1_matches_theory() -> None:
    # For an AR(1), G = 2 phi / ((1-phi)^2 (1-phi^2)), g = 1/(1-phi)^2 (in units of the
    # shock variance, which cancels), D = 2 g^2 and b = (2 G^2 / D)^(1/3) n^(1/3).
    phi, n = 0.5, 20_000
    big_g = 2 * phi / ((1 - phi) ** 2 * (1 - phi**2))
    small_g = 1 / (1 - phi) ** 2
    theory = (2 * big_g**2 / (2 * small_g**2)) ** (1 / 3) * n ** (1 / 3)
    assert theory == pytest.approx(32.9, abs=0.05)
    estimate = optimal_block_length(ar1(phi, n, 0))
    assert abs(estimate - theory) < 0.3 * theory


def test_block_length_white_noise_is_small() -> None:
    noise = np.random.default_rng(0).standard_normal(5000)
    assert 1.0 <= optimal_block_length(noise) < 3.0


def test_block_length_constant_is_one() -> None:
    # 0.1 is not exact in binary, so the computed mean may differ from it in the last bit.
    assert optimal_block_length(np.full(1000, 0.1)) == 1.0
    assert optimal_block_length(np.zeros(50)) == 1.0
    assert optimal_block_length(np.array([3.0])) == 1.0


def test_block_length_by_hand() -> None:
    # x = 2 + y with y = (1, -1, 0, 1, 0, 0, -2, 1, 0, -1, 0, 1); n = 12, mean 2 exactly,
    # so the centred series is y. Sums of y_t y_(t+k) for k = 0..6: 10, -3, -3, 1, 2, 0, -4,
    # so R(k) = those / 12 and rho(1..6) = -0.3, -0.3, 0.1, 0.2, 0, -0.4.
    # K = max(5, ceil(sqrt(log10 12))) = max(5, ceil(1.039)) = 5;
    # c sqrt(log10 n / n) = 2 sqrt(1.0792 / 12) = 0.5998.
    # m = 1: |rho(2..6)| = 0.3, 0.1, 0.2, 0, 0.4 are all below 0.5998, so m_hat = 1.
    # M = min(2 m_hat, floor(12 / 2)) = 2; lambda(1/2) = 1, lambda(2/2) = 0.
    # g = R(0) + 2 lambda(1/2) R(1) = 10/12 - 6/12 = 1/3.
    # G = 2 lambda(1/2) |1| R(1) = -6/12 = -1/2.
    # D_SB = 2 g^2 = 2/9, so 2 G^2 / D = (1/2) / (2/9) = 9/4 and
    # b = (9/4 * 12)^(1/3) = 27^(1/3) = 3, inside [1, min(3 sqrt 12, 12/3)] = [1, 4].
    # The wrong constants give D = (4/3) g^2 -> 40.5^(1/3) = 3.434 and D = g^2 -> 54^(1/3) =
    # 3.780, both also unclipped, so the test tells them apart.
    y = np.array([1, -1, 0, 1, 0, 0, -2, 1, 0, -1, 0, 1], dtype=np.float64)
    assert optimal_block_length(2.0 + y) == pytest.approx(3.0, rel=1e-12)


def test_block_length_stays_within_bounds() -> None:
    # Clipped to [1, min(3 sqrt(n), n/3)]: a strongly persistent short series hits the cap.
    x = ar1(0.99, 60, 4)
    assert 1.0 <= optimal_block_length(x) <= 20.0


def test_block_length_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="nan"):
        optimal_block_length(np.array([1.0, math.nan, 2.0]))
    with pytest.raises(ValueError, match="0"):
        optimal_block_length(np.array([]))


def test_bootstrap_mean_is_unbiased() -> None:
    # Each resampled position is marginally uniform over the days, so E[path mean] = mean.
    pnl = ar1(0.3, 400, 5) + 0.2
    paths = stationary_indices(len(pnl), 10.0, 2000, np.random.default_rng(6))
    annual = 252 * pnl[paths].mean(axis=1)
    error = 4 * annual.std(ddof=1) / math.sqrt(len(annual))
    assert abs(annual.mean() - 252 * pnl.mean()) < error


def test_iid_bootstrap_variance_of_mean() -> None:
    # With mean_block = 1 each path is n iid draws from the sample, so the path mean has
    # variance sigma^2 / n with sigma^2 the population variance s^2 (n - 1) / n.
    pnl = np.random.default_rng(7).standard_normal(200)
    n = len(pnl)
    paths = stationary_indices(n, 1.0, 2000, np.random.default_rng(8))
    means = pnl[paths].mean(axis=1)
    expected = pnl.var(ddof=1) * (n - 1) / n**2
    assert means.var(ddof=1) == pytest.approx(expected, rel=0.10)


def test_iid_bootstrap_percentiles_match_normal_theory() -> None:
    # The resampled annual P/L is about N(252 mean, 252^2 sigma^2 / n); its 5th, 50th and
    # 95th percentiles are 252 (mean -/0/+ 1.645 sigma / sqrt n). With 1,000 paths the
    # sample 5th percentile has a standard error of about 0.07 of the spread.
    pnl = np.random.default_rng(9).standard_normal(1000) + 0.05
    n = len(pnl)
    days = business_days(date(2020, 1, 1), n)
    result = bootstrap(pnl, days, n_paths=1000, seed=0, mean_block=1.0)
    spread = 252 * pnl.std(ddof=0) / math.sqrt(n)
    z = NormalDist().inv_cdf(0.95)
    centre = 252 * pnl.mean()
    assert result.annual_pnl.p5 == pytest.approx(centre - z * spread, abs=0.3 * spread)
    assert result.annual_pnl.p50 == pytest.approx(centre, abs=0.3 * spread)
    assert result.annual_pnl.p95 == pytest.approx(centre + z * spread, abs=0.3 * spread)
    assert result.n_paths == 1000
    assert result.mean_block == 1.0
    assert result.reason == ""


def test_same_seed_same_result() -> None:
    pnl = ar1(0.2, 300, 10)
    days = business_days(date(2021, 3, 1), len(pnl))
    first = bootstrap(pnl, days, n_paths=250, seed=42)
    second = bootstrap(pnl, days, n_paths=250, seed=42)
    other = bootstrap(pnl, days, n_paths=250, seed=43)
    for name in ("sharpe", "annual_pnl", "max_drawdown"):
        assert getattr(first, name) == getattr(second, name)
    assert first.mean_block == second.mean_block
    assert first.band_days == second.band_days
    np.testing.assert_array_equal(first.band, second.band)
    assert first.sharpe != other.sharpe


def test_band_is_on_month_ends() -> None:
    pnl = ar1(0.1, 130, 11) + 0.1
    days = business_days(date(2022, 1, 3), len(pnl))
    result = bootstrap(pnl, days, n_paths=200, seed=0)
    last_of_month: dict[tuple[int, int], date] = {}
    for day in days:
        last_of_month[day.year, day.month] = day
    assert result.band_days == tuple(sorted(last_of_month.values()))
    assert result.band_days[-1] == days[-1]
    assert result.band.shape == (len(result.band_days), 3)
    assert np.all(result.band[:, 0] <= result.band[:, 1])
    assert np.all(result.band[:, 1] <= result.band[:, 2])


@pytest.mark.edge
@pytest.mark.parametrize("n", [0, 1])
def test_too_short_is_undefined_not_an_error(n: int) -> None:
    pnl = np.full(n, 1.5)
    days = business_days(date(2026, 6, 1), n)
    result = bootstrap(pnl, days)
    assert result.reason
    assert str(n) in result.reason
    assert math.isnan(result.mean_block)
    for name in ("sharpe", "annual_pnl", "max_drawdown"):
        stats = getattr(result, name)
        assert math.isnan(stats.p5)
        assert math.isnan(stats.p50)
        assert math.isnan(stats.p95)
    assert result.band_days == ()
    assert result.band.shape == (0, 3)


@pytest.mark.edge
def test_zero_pnl_has_undefined_sharpe() -> None:
    # A book that never earns: no block structure (length 1), no volatility (Sharpe nan),
    # every path's P/L and drawdown exactly 0.
    pnl = np.zeros(300)
    days = business_days(date(2019, 1, 1), len(pnl))
    result = bootstrap(pnl, days, n_paths=100)
    assert result.mean_block == 1.0
    assert result.reason == ""
    assert math.isnan(result.sharpe.p5)
    assert math.isnan(result.sharpe.p50)
    assert math.isnan(result.sharpe.p95)
    assert (result.annual_pnl.p5, result.annual_pnl.p95) == (0.0, 0.0)
    assert (result.max_drawdown.p5, result.max_drawdown.p95) == (0.0, 0.0)
    np.testing.assert_array_equal(result.band, np.zeros((len(result.band_days), 3)))


@pytest.mark.edge
@pytest.mark.parametrize("n_paths", [0, -5, 1001])
def test_path_count_is_limited(n_paths: int) -> None:
    pnl = np.ones(10)
    days = business_days(date(2020, 1, 1), 10)
    with pytest.raises(ValueError, match=str(n_paths)):
        bootstrap(pnl, days, n_paths=n_paths)


@pytest.mark.edge
def test_bootstrap_rejects_malformed_input() -> None:
    days = business_days(date(2020, 1, 1), 10)
    with pytest.raises(ValueError, match="9"):
        bootstrap(np.ones(9), days)
    with pytest.raises(ValueError, match="inf"):
        bootstrap(np.array([1.0] * 9 + [math.inf]), days)
    with pytest.raises(ValueError, match=r"0\.5"):
        bootstrap(np.ones(10), days, mean_block=0.5)
    with pytest.raises(ValueError, match="2020-01-02"):
        bootstrap(np.ones(10), (days[1], *days[:1], *days[2:]))
