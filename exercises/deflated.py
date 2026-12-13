"""Exercise 5: the deflated Sharpe ratio's two building blocks.

Fill in ``expected_max_sharpe`` and ``probabilistic_sharpe`` below, then check your work
against the engine's own tests:

    pytest exercises/test_deflated.py

Rules of the game
-----------------
- Work from walkthroughs/05_deflated_sharpe_and_sensitivity.ipynb, not from the engine's
  source. Look at src/backtestlab/luck/deflated.py only after your version passes.
- **Both functions work in daily units**, inputs and outputs: a daily Sharpe is the mean
  daily P/L over its standard deviation, *not* multiplied by sqrt(252). An annual Sharpe
  S is S / sqrt(252) a day, and a variance of annual Sharpes V is V / 252 in daily units.
  (Everywhere else in backtestlab a Sharpe is annual unless its name says daily; these two
  are the exception, because the paper's formulas are written per observation.)
- ``norm.ppf`` is the normal quantile, written Phi^-1 below, and ``norm.cdf`` the normal
  distribution function Phi. ``math.e`` is e, and ``EULER_GAMMA`` is gamma.

Symbols
-------
N       ``trials``, the number of tries the best one was picked from (at least 1)
V       ``variance``, the variance of the daily Sharpes across those tries (a squared daily
        Sharpe, at least 0)
SR      ``sharpe``, the daily Sharpe of one series of ``n`` daily returns
SR*     ``benchmark``, the daily Sharpe to beat
g3, g4  ``skew`` and ``kurtosis`` of the daily returns; the kurtosis is *not* excess, so
        it is 3 for normal returns
"""

import math  # noqa: F401

from scipy.stats import norm  # noqa: F401

EULER_GAMMA = 0.5772156649015329
"""The Euler-Mascheroni constant (``numpy.euler_gamma``)."""


def expected_max_sharpe(trials: int, variance: float) -> float:
    r"""Return the expected best daily Sharpe of ``trials`` luck-only strategies.

    .. math::
        SR_0 = \sqrt{V}\,\Big[(1-\gamma)\,\Phi^{-1}\big(1-\tfrac{1}{N}\big)
        + \gamma\,\Phi^{-1}\big(1-\tfrac{1}{N e}\big)\Big]

    In words: SR_0 = sqrt(V) * ((1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e))).
    Both the input ``variance`` and the result are in daily units (see the module notes).

    Return exactly ``0.0`` when N = 1 (one try has nothing to be picked from, and
    Phi^-1(0) would be minus infinity) or when V = 0 (the tries are all alike). You may
    assume N >= 1 and V >= 0.

    Check: the paper's example has N = 100 and an annual variance of 0.5 with 250 days a
    year, so V = 0.5 / 250; SR_0 is then about 0.1132 (daily).

    Bailey, D. H. and Lopez de Prado, M. (2014), "The Deflated Sharpe Ratio: Correcting for
    Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio
    Management* 40(5), 94-107.
    """
    raise NotImplementedError("your turn: the expected best of N normal draws, times sqrt(V)")


def probabilistic_sharpe(
    sharpe: float, benchmark: float, n: int, skew: float, kurtosis: float
) -> float:
    r"""Return the chance that the true daily Sharpe exceeds ``benchmark``.

    .. math::
        \text{PSR} = \Phi\!\left(\frac{(SR - SR^*)\sqrt{n-1}}
        {\sqrt{1 - \gamma_3\,SR + \tfrac{\gamma_4 - 1}{4}\,SR^2}}\right)

    In words: PSR = Phi((SR - SR*) * sqrt(n - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR**2)),
    with every Sharpe in daily units and g4 the non-excess kurtosis (3 for normal returns).

    Return ``math.nan`` when the number under the square root in the denominator is not
    positive (zero or negative): the formula has no answer there. Return a plain
    ``float``. You may assume n >= 2.

    Checks: with normal returns (g3 = 0, g4 = 3) the denominator is sqrt(1 + SR**2 / 2).
    The paper's example: SR = 2.5 / sqrt(250), SR* = 0.1132, n = 1250, g3 = -3, g4 = 10
    gives about 0.900.

    Bailey, D. H. and Lopez de Prado, M. (2012), "The Sharpe Ratio Efficient Frontier",
    *Journal of Risk* 15(2), 3-44; used with SR* = SR_0 as the deflated Sharpe ratio in
    Bailey and Lopez de Prado (2014).
    """
    raise NotImplementedError("your turn: the normal cdf of the standardised Sharpe gap")
