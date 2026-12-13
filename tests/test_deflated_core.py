"""The deflated Sharpe's two building blocks, in daily units.

Every test takes ``impl``, the module whose ``expected_max_sharpe`` and
``probabilistic_sharpe`` are checked: the engine's ``backtestlab.luck.deflated`` here, your
``exercises/deflated.py`` in ``exercises/test_deflated.py``.
"""

import math
from typing import Protocol

from scipy.stats import norm


class DeflatedImpl(Protocol):
    """What these tests need from ``impl``."""

    def expected_max_sharpe(self, trials: int, variance: float) -> float: ...

    def probabilistic_sharpe(
        self, sharpe: float, benchmark: float, n: int, skew: float, kurtosis: float
    ) -> float: ...


def test_paper_example(impl: DeflatedImpl) -> None:
    """Bailey and Lopez de Prado (2014), *Journal of Portfolio Management* 40(5), 94-107, section 4.

    Annual SR 2.5, T = 1250 daily returns, N = 100 tries, annual variance of the Sharpes
    0.5, skew -3, kurtosis 10, 250 days a year. The paper reports SR_0 of about 0.1132
    (daily) and a DSR of about 0.9004. (Section 4 of the paper, no page cited; checked here by
    hand: 2.5/sqrt(250) = 0.1581, so z = 1.58, then 1.283 after the skew and kurtosis
    correction, and Phi(1.283) = 0.900.)
    """
    days = 250
    sr0 = impl.expected_max_sharpe(100, 0.5 / days)
    assert sr0 == abs(sr0)
    assert abs(sr0 - 0.1132) < 1e-4
    dsr = impl.probabilistic_sharpe(2.5 / math.sqrt(days), sr0, 1250, -3.0, 10.0)
    assert abs(dsr - 0.9004) < 1e-3


def test_one_trial_has_zero_benchmark(impl: DeflatedImpl) -> None:
    assert impl.expected_max_sharpe(1, 0.7) == 0.0
    assert impl.expected_max_sharpe(50, 0.0) == 0.0


def test_normal_returns_psr_closed_form(impl: DeflatedImpl) -> None:
    sr, star, n = 0.08, 0.03, 500
    expected = norm.cdf((sr - star) * math.sqrt(n - 1) / math.sqrt(1 + sr**2 / 2))
    assert abs(impl.probabilistic_sharpe(sr, star, n, 0.0, 3.0) - expected) < 1e-12
