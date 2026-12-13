"""Exercise 4: the stationary bootstrap's resampling scheme.

Fill in ``stationary_indices`` below, then check your work against the engine's own tests:

    pytest exercises/test_bootstrap.py

Rules of the game
-----------------
- Work from walkthroughs/04_bootstrap_and_random_strategies.ipynb, not from the engine's
  source. Look at src/backtestlab/luck/bootstrap.py only after your version passes.
- Take every random number from the generator you are given (``rng.integers`` and
  ``rng.random``). No ``np.random.seed``, no ``random`` module: the same generator state
  must always give the same paths.
- A plain loop over paths and days is fine. The tests ask for at most 100,000 indices at a
  time; vectorise only if you want to.

Symbols
-------
n       the number of days in the series; a day's index runs from 0 to n - 1
b       ``mean_block``, the mean length of a block of consecutive days (at least 1)
p       1 / b, the chance that a step starts a new block
I_t     the index of the day placed at position t of a path
"""

import numpy as np
from numpy.typing import NDArray


def stationary_indices(
    n: int, mean_block: float, n_paths: int, rng: np.random.Generator
) -> NDArray[np.int64]:
    r"""Return ``n_paths`` rows of ``n`` resampled day indices (the stationary bootstrap).

    Each row is one resampled path: row ``r``, column ``t`` says which real day goes in
    position ``t`` of path ``r``. Build each path from left to right, with ``p = 1 /
    mean_block``:

    1. ``I_0`` is a uniform draw from 0..n-1: ``rng.integers(0, n)`` (the upper bound is
       excluded).
    2. For ``t = 1 .. n-1``, toss a coin that comes up "new block" with probability ``p``
       (``rng.random() < p``):

       - new block: ``I_t`` is a fresh uniform draw from 0..n-1;
       - otherwise the block goes on: ``I_t = (I_(t-1) + 1) mod n``. After the last day
         (n - 1) comes the first (0): the series is read as a circle.

    Return an ``np.int64`` array of shape ``(n_paths, n)`` (``n_paths`` may be 0). You may
    assume ``n >= 1``, ``mean_block >= 1`` and ``n_paths >= 0``.

    So blocks of consecutive days have random, geometric lengths with mean ``mean_block``,
    and with ``mean_block = 1`` every step is a fresh draw: the i.i.d. bootstrap, which
    ignores the order of days. Thanks to the random lengths and the wrap, every position
    of a path is equally likely to hold any day, so a resampled series is stationary.

    Politis, D. N. and Romano, J. P. (1994), "The Stationary Bootstrap", *Journal of the
    American Statistical Association* 89(428), 1303-1313, section 2.
    """
    raise NotImplementedError("your turn: start each path at a random day, then go on or jump")
