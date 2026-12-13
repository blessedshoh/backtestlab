"""The stationary bootstrap's resampling scheme: which days each resampled path takes.

Politis and Romano (1994): a path starts at a uniform day; each next day is the previous one
plus 1 (wrapping from the last day to the first) with probability 1 - 1/mean_block, or a
fresh uniform day otherwise. Every test takes ``impl``, the module whose
``stationary_indices`` is checked: the engine's ``backtestlab.luck.bootstrap`` here, your
``exercises/bootstrap.py`` in ``exercises/test_bootstrap.py``.
"""

import math
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class BootstrapImpl(Protocol):
    """What these tests need from ``impl``."""

    def stationary_indices(
        self, n: int, mean_block: float, n_paths: int, rng: np.random.Generator
    ) -> NDArray[np.int64]: ...


def continuation_share(paths: NDArray[np.int64], n: int) -> tuple[float, int]:
    """Share of steps whose index is the previous index + 1 (mod n), and the step count."""
    steps = paths[:, 1:] == (paths[:, :-1] + 1) % n
    return float(steps.mean()), steps.size


def test_indices_in_range_and_shape(impl: BootstrapImpl) -> None:
    paths = impl.stationary_indices(37, 4.0, 11, np.random.default_rng(0))
    assert paths.shape == (11, 37)
    assert paths.dtype == np.int64
    assert paths.min() >= 0
    assert paths.max() <= 36


def test_mean_block_one_is_iid(impl: BootstrapImpl) -> None:
    # Every step is a fresh uniform draw, so it lands on previous + 1 with probability 1/n.
    n = 50
    paths = impl.stationary_indices(n, 1.0, 400, np.random.default_rng(1))
    share, steps = continuation_share(paths, n)
    assert steps >= 19_600
    p = 1 / n
    assert abs(share - p) < 4 * math.sqrt(p * (1 - p) / steps)


def test_block_continuation_rate(impl: BootstrapImpl) -> None:
    # Continue with probability 0.9; a fresh draw (0.1) also lands on previous + 1 w.p. 1/n.
    n = 500
    paths = impl.stationary_indices(n, 10.0, 200, np.random.default_rng(2))
    share, steps = continuation_share(paths, n)
    p = 0.9 + 0.1 / n
    assert abs(share - p) < 4 * math.sqrt(p * (1 - p) / steps)


def test_wraps_around(impl: BootstrapImpl) -> None:
    # With a huge mean block each path is one long block, so it must pass from n - 1 to 0.
    n = 10
    paths = impl.stationary_indices(n, 1e9, 20, np.random.default_rng(3))
    wraps = (paths[:, :-1] == n - 1) & (paths[:, 1:] == 0)
    assert wraps.any()
