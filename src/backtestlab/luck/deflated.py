r"""The deflated Sharpe ratio: is the best of several tries more than luck.

Trying many strategies and keeping the best inflates its Sharpe. The deflated Sharpe ratio
(DSR) compares this run's Sharpe with the Sharpe the best of N noise strategies is expected
to reach, and corrects the comparison for skew and fat tails.

``expected_max_sharpe`` and ``probabilistic_sharpe`` work in **daily** (non-annualised)
units, both inputs and outputs. ``DeflatedSharpe`` reports annualised Sharpes (252 days)
except ``probability`` and ``p_value``.

References
----------
.. [1] Bailey, D. H. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting
   for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio
   Management* 40(5), 94-107.
.. [2] Bailey, D. H. and Lopez de Prado, M. (2012), "The Sharpe Ratio Efficient Frontier",
   *Journal of Risk* 15(2), 3-44 (the probabilistic Sharpe ratio).
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from backtestlab.metrics import TRADING_DAYS, pnl_stats

MAX_SHARPES = 1000
_EULER_GAMMA = float(np.euler_gamma)

Array = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Attempts:
    """The visitor's earlier tries.

    ``count`` is the number of distinct earlier runs, ``sharpes`` the annualised in-sample
    Sharpes of some of them (most recent last; possibly fewer than ``count``).
    """

    count: int
    sharpes: tuple[float, ...]

    def __post_init__(self) -> None:
        """Reject malformed counts and Sharpes, naming the value."""
        if isinstance(self.count, bool) or not isinstance(self.count, int):
            msg = f"attempt count must be an integer, got {self.count!r}"
            raise ValueError(msg)  # noqa: TRY004 (the caller's data is a value error)
        if self.count < 0:
            msg = f"attempt count must be at least 0, got {self.count}"
            raise ValueError(msg)
        bad = [s for s in self.sharpes if not math.isfinite(s)]
        if bad:
            msg = f"attempt Sharpes must be finite numbers, got {bad[0]!r}"
            raise ValueError(msg)
        if len(self.sharpes) > self.count:
            msg = f"got {len(self.sharpes)} Sharpes for only {self.count} attempts"
            raise ValueError(msg)
        if len(self.sharpes) > MAX_SHARPES:
            msg = f"at most {MAX_SHARPES} attempt Sharpes are used, got {len(self.sharpes)}"
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class DeflatedSharpe:
    """The deflated Sharpe of one run; Sharpes are annualised.

    ``trials`` is N, the earlier tries plus this one. ``benchmark`` is the expected best
    Sharpe of N luck-only tries, and ``excess_sharpe = sharpe - benchmark``. ``probability``
    is the DSR (the chance the true Sharpe exceeds the benchmark) and ``p_value`` is
    ``1 - probability``. ``deflated`` is False when fewer than 2 earlier Sharpes
    (``attempts.sharpes``) were recorded: then there is no spread across tries, the
    benchmark is 0, and ``reason`` says so. Every number but ``trials`` is ``nan`` when
    the in-sample Sharpe is undefined.
    """

    trials: int
    sharpe: float
    benchmark: float
    excess_sharpe: float
    probability: float
    p_value: float
    deflated: bool
    reason: str


def expected_max_sharpe(trials: int, variance: float) -> float:
    r"""Return the expected best Sharpe of ``trials`` luck-only strategies (daily units).

    .. math::
        SR_0 = \sqrt{V}\left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right)
        + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{N e}\right)\right]

    with :math:`N` = ``trials``, :math:`V` = ``variance`` of the Sharpes across tries (daily
    units, so a squared daily Sharpe), :math:`\gamma` the Euler-Mascheroni constant and
    :math:`\Phi^{-1}` the normal quantile. It is 0 when :math:`N = 1` or :math:`V = 0`.
    Bailey and Lopez de Prado (2014) [1]_, eq. for :math:`SR_0`.
    """
    if trials < 1:
        msg = f"trials must be at least 1, got {trials}"
        raise ValueError(msg)
    if variance < 0.0 or not math.isfinite(variance):
        msg = f"variance must be a finite number >= 0, got {variance}"
        raise ValueError(msg)
    if trials == 1 or variance == 0.0:
        return 0.0
    quantile = (1 - _EULER_GAMMA) * stats.norm.ppf(1 - 1 / trials) + _EULER_GAMMA * stats.norm.ppf(
        1 - 1 / (trials * math.e)
    )
    return math.sqrt(variance) * float(quantile)


def probabilistic_sharpe(
    sharpe: float, benchmark: float, n: int, skew: float, kurtosis: float
) -> float:
    r"""Return the chance that the true Sharpe exceeds ``benchmark`` (daily units).

    .. math::
        \text{PSR} = \Phi\!\left(\frac{(SR - SR^*)\sqrt{n-1}}
        {\sqrt{1 - \gamma_3 SR + \tfrac{\gamma_4 - 1}{4} SR^2}}\right)

    with :math:`SR` the Sharpe of ``n`` daily returns, :math:`SR^*` the ``benchmark``,
    :math:`\gamma_3` the ``skew`` and :math:`\gamma_4` the ``kurtosis`` (non-excess: 3 for
    a normal). It is ``nan`` when the square root's argument is not positive.
    Bailey and Lopez de Prado (2012) [2]_; used as the DSR in (2014) [1]_ with
    :math:`SR^* = SR_0`.
    """
    if n < 2:  # noqa: PLR2004 (the formula has sqrt(n - 1) and needs a spread)
        msg = f"n must be at least 2, got {n}"
        raise ValueError(msg)
    radicand = 1.0 - skew * sharpe + (kurtosis - 1.0) / 4.0 * sharpe**2
    if not radicand > 0.0:
        return math.nan
    z = (sharpe - benchmark) * math.sqrt(n - 1) / math.sqrt(radicand)
    return float(stats.norm.cdf(z))


def deflated_sharpe(pnl: Array, attempts: Attempts) -> DeflatedSharpe:
    r"""Return the deflated Sharpe of live in-sample daily P/L ``pnl`` given the earlier tries.

    :math:`N` = ``attempts.count + 1``. :math:`V` is the sample variance (ddof 1) of the
    earlier annualised Sharpes and this run's, divided by 252 to be a daily figure. The
    benchmark is :math:`SR_0` from :func:`expected_max_sharpe`, and the DSR is
    :func:`probabilistic_sharpe` of this run's daily Sharpe against it, with the skew and
    non-excess kurtosis of ``pnl``. With fewer than 2 earlier Sharpes, :math:`SR_0 = 0` and
    ``deflated`` is False. See Bailey and Lopez de Prado (2014) [1]_.
    """
    trials = attempts.count + 1
    annual = pnl_stats(pnl).sharpe
    if not math.isfinite(annual):
        nan = math.nan
        return DeflatedSharpe(
            trials, nan, nan, nan, nan, nan, deflated=False,
            reason="the in-sample Sharpe is undefined (fewer than 2 live days, or constant P/L)",
        )  # fmt: skip
    root = math.sqrt(TRADING_DAYS)
    deflated = len(attempts.sharpes) >= 2  # noqa: PLR2004
    if deflated:
        variance = float(np.var([*attempts.sharpes, annual], ddof=1)) / TRADING_DAYS
        benchmark = expected_max_sharpe(trials, variance)
        reason = ""
    else:
        benchmark = 0.0
        reason = (
            f"only {len(attempts.sharpes)} earlier Sharpes were recorded, so there is no "
            "spread across tries: the Sharpe is not deflated"
        )
    probability = probabilistic_sharpe(
        annual / root,
        benchmark,
        len(pnl),
        float(stats.skew(pnl)),
        float(stats.kurtosis(pnl, fisher=False)),
    )
    return DeflatedSharpe(
        trials=trials,
        sharpe=annual,
        benchmark=benchmark * root,
        excess_sharpe=annual - benchmark * root,
        probability=probability,
        p_value=1.0 - probability,
        deflated=deflated,
        reason=reason,
    )
