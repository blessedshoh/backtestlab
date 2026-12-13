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
from numbers import Real

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from backtestlab.metrics import TRADING_DAYS, pnl_stats

MAX_SHARPES = 1000
"""At most this many earlier Sharpes are used."""

MAX_COUNT = 1_000_000
"""At most this many earlier tries. Far above what anyone runs by hand, and it keeps the
expected best finite: for N = 10**6 + 1 the bracket of :func:`expected_max_sharpe` is about
4.9 standard deviations."""

MAX_ABS_SHARPE = 100.0
"""An earlier annual Sharpe must lie in [-100, 100]. That is a daily Sharpe of about 6.3: a
mean daily P/L six standard deviations above zero, a strategy that essentially never has a
losing day. Real ones lie far below; the bound keeps the variance of the Sharpes finite."""

_EULER_GAMMA = float(np.euler_gamma)
_SHOWN = 60  # characters of a rejected value shown in an error message

Array = NDArray[np.float64]


def _shown(value: object) -> str:
    """Return ``repr(value)``, shortened; a huge integer is described by its size instead."""
    if isinstance(value, int) and not isinstance(value, bool) and abs(value) > 10**18:
        return f"an integer of {value.bit_length()} bits"
    text = repr(value)
    return text if len(text) <= _SHOWN else f"{text[: _SHOWN - 3]}..."


def _checked_sharpe(item: object) -> float:
    """Return one earlier annual Sharpe as a float, or raise ``ValueError`` naming it."""
    number: int | float
    # An int is kept exact (float() of a huge one overflows); a bool is not a Sharpe.
    if isinstance(item, bool):
        msg = f"attempt Sharpes must be numbers, not a bool, got {item!r}"
        raise ValueError(msg)  # noqa: TRY004 (the caller's data is a value error)
    if isinstance(item, int | float):
        number = item
    elif isinstance(item, Real):
        number = float(item)
    else:
        msg = f"attempt Sharpes must be numbers, got {_shown(item)}"
        raise ValueError(msg)  # noqa: TRY004 (the caller's data is a value error)
    # The comparison is False for nan, so nan and +-inf fail here too.
    if not -MAX_ABS_SHARPE <= number <= MAX_ABS_SHARPE:
        msg = (
            f"attempt Sharpes must be finite annual Sharpes from {-MAX_ABS_SHARPE:g} to "
            f"{MAX_ABS_SHARPE:g}, got {_shown(item)}"
        )
        raise ValueError(msg)
    return float(number)


@dataclass(frozen=True, slots=True)
class Attempts:
    """The visitor's earlier tries.

    ``count`` is the number of distinct earlier runs, from 0 to :data:`MAX_COUNT`.
    ``sharpes`` holds the annualised in-sample Sharpes of some of them (most recent last;
    possibly fewer than ``count``, at most :data:`MAX_SHARPES`), each a real number (not a
    bool) in [-:data:`MAX_ABS_SHARPE`, :data:`MAX_ABS_SHARPE`]. A list is accepted, as a
    browser's JSON array arrives, and stored as a tuple of floats; any other container is
    rejected.

    Raises
    ------
    ValueError
        For any other value, naming it: this is the guard for data from a browser.
    """

    count: int
    sharpes: tuple[float, ...]

    def __post_init__(self) -> None:
        """Reject malformed counts and Sharpes, naming the value; store Sharpes as floats."""
        count: object = self.count
        if isinstance(count, bool) or not isinstance(count, int):
            msg = f"attempt count must be an integer, got {_shown(count)}"
            raise ValueError(msg)  # noqa: TRY004 (the caller's data is a value error)
        if not 0 <= count <= MAX_COUNT:
            msg = f"attempt count must be from 0 to {MAX_COUNT:,}, got {_shown(count)}"
            raise ValueError(msg)
        sharpes: object = self.sharpes
        if not isinstance(sharpes, tuple | list):
            msg = (
                "attempt Sharpes must be a list or tuple of numbers, got "
                f"{type(sharpes).__name__} {_shown(sharpes)}"
            )
            raise ValueError(msg)  # noqa: TRY004
        if len(sharpes) > MAX_SHARPES:
            msg = f"at most {MAX_SHARPES} attempt Sharpes are used, got {len(sharpes)}"
            raise ValueError(msg)
        checked = tuple(_checked_sharpe(value) for value in sharpes)
        if len(sharpes) > count:
            msg = f"got {len(sharpes)} Sharpes for only {count} attempts"
            raise ValueError(msg)
        object.__setattr__(self, "sharpes", checked)


@dataclass(frozen=True, slots=True)
class DeflatedSharpe:
    """The deflated Sharpe of one run; Sharpes are annualised.

    ``trials`` is N, the earlier tries plus this one. ``benchmark`` is the expected best
    Sharpe of N luck-only tries, and ``excess_sharpe = sharpe - benchmark``. ``probability``
    is the DSR (the chance the true Sharpe exceeds the benchmark) and ``p_value`` is
    ``1 - probability``. ``deflated`` is False only when there were no earlier tries
    (``attempts.count == 0``): then N = 1, the benchmark is 0 and ``reason`` says the
    Sharpe is not deflated. With earlier tries but fewer than 2 recorded Sharpes it is
    still deflated, with the variance across tries assumed from noise, and ``reason``
    says so; otherwise ``reason`` is empty. Every number but ``trials`` is ``nan`` when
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
    :math:`\Phi^{-1}(1 - q)` is computed as the upper-tail quantile of :math:`q`
    (``norm.isf``), which stays finite for large :math:`N`, where :math:`1 - 1/N` would
    round to 1. Bailey and Lopez de Prado (2014) [1]_, eq. for :math:`SR_0`.

    Raises
    ------
    ValueError
        If ``trials`` is below 1 or so large that the quantile is infinite (beyond about
        :math:`10^{300}`), or ``variance`` is negative or not finite.
    """
    if trials < 1:
        msg = f"trials must be at least 1, got {_shown(trials)}"
        raise ValueError(msg)
    if variance < 0.0 or not math.isfinite(variance):
        msg = f"variance must be a finite number >= 0, got {variance}"
        raise ValueError(msg)
    if trials == 1 or variance == 0.0:
        return 0.0
    tail = 1 / trials  # an exact int division: no overflow for a huge trials
    quantile = float(
        (1 - _EULER_GAMMA) * stats.norm.isf(tail) + _EULER_GAMMA * stats.norm.isf(tail / math.e)
    )
    if not math.isfinite(quantile):
        msg = f"trials is too large for a finite expected best, got {_shown(trials)}"
        raise ValueError(msg)
    return math.sqrt(variance) * quantile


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

    :math:`N` = ``attempts.count + 1``. With at least 2 earlier Sharpes, :math:`V` is the
    sample variance (ddof 1) of the earlier annualised Sharpes and this run's, divided by
    252 to be a daily figure. With fewer, :math:`V = 1/T`, :math:`T` = ``len(pnl)``: the
    variance of a daily Sharpe estimated from :math:`T` days when the true Sharpe is 0
    (Lo, 2002 [3]_, eq. 13 at SR = 0), that is, the spread of luck-only tries. The
    benchmark is :math:`SR_0` from :func:`expected_max_sharpe`, and the DSR is
    :func:`probabilistic_sharpe` of this run's daily Sharpe against it, with the skew and
    non-excess kurtosis of ``pnl``. With no earlier tries (``count == 0``), :math:`N = 1`,
    :math:`SR_0 = 0` and ``deflated`` is False. See Bailey and Lopez de Prado (2014) [1]_.

    References
    ----------
    .. [3] Lo, A. W. (2002), "The Statistics of Sharpe Ratios", *Financial Analysts
       Journal* 58(4), 36-52.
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
    recorded = len(attempts.sharpes)
    deflated = attempts.count > 0
    if not deflated:
        benchmark = 0.0
        reason = (
            "no earlier tries were counted, so N = 1, the benchmark is 0 and the Sharpe "
            "is not deflated"
        )
    elif recorded >= 2:  # noqa: PLR2004 (a variance needs two earlier values and this one)
        variance = float(np.var([*attempts.sharpes, annual], ddof=1)) / TRADING_DAYS
        benchmark = expected_max_sharpe(trials, variance)
        reason = ""
    else:
        benchmark = expected_max_sharpe(trials, 1.0 / len(pnl))
        reason = (
            f"fewer than 2 earlier Sharpes were recorded ({recorded}), so the variance "
            f"across tries was assumed from noise: V = 1/T with T = {len(pnl)} in-sample days"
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
