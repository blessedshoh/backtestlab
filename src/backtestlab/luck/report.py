"""``luck_report``: every luck test for one set of settings, and the verdict."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from backtestlab.backtest import BacktestResult, BacktestSettings, run_shared, shared_factors
from backtestlab.deadline import check_deadline
from backtestlab.luck.bootstrap import MAX_PATHS, BootstrapResult, bootstrap
from backtestlab.luck.deflated import Attempts, DeflatedSharpe, deflated_sharpe
from backtestlab.luck.sensitivity import Sensitivity, sensitivity
from backtestlab.luck.shifts import MAX_SHIFTS, ShiftResult, random_shifts
from backtestlab.luck.verdict import Verdict, verdict
from backtestlab.market import MarketHistory
from backtestlab.metrics import SplitMetrics, live_start, split_metrics


@dataclass(frozen=True, slots=True)
class LuckReport:
    """One run's luck tests. ``bootstrap`` is (in-sample, out-of-sample, full)."""

    result: BacktestResult
    metrics: SplitMetrics
    bootstrap: tuple[BootstrapResult, BootstrapResult, BootstrapResult]
    random: ShiftResult
    deflated: DeflatedSharpe
    sensitivity: Sensitivity
    verdict: Verdict
    seed: int


def _check_count(name: str, value: int, limit: int) -> None:
    if type(value) is not int or not 1 <= value <= limit:  # a bool is not an int here
        msg = f"{name} must be an integer from 1 to {limit}, got {value!r}"
        raise ValueError(msg)


def luck_report(
    market: MarketHistory,
    settings: BacktestSettings,
    attempts: Attempts,
    n_bootstrap: int = 1000,
    n_random: int = 1000,
    seed: int = 0,
    *,
    deadline: float | None = None,
) -> LuckReport:
    r"""Run the backtest, then the bootstrap, random shifts, deflated Sharpe and sensitivity.

    The statistics cover live days (see :func:`backtestlab.metrics.live_start`) with a
    finite P/L. The bootstrap runs on the in-sample, out-of-sample and full live P/L; the
    deflated Sharpe and the sensitivity use in-sample numbers only. The seeds of the
    bootstrap (three) and of the random shifts come from ``numpy.random.SeedSequence(seed)
    .spawn(4)``, one child each, so no two share a stream. The verdict is
    :func:`backtestlab.luck.verdict.verdict` on the in-sample and out-of-sample Sharpe, the
    out-of-sample share of random strategies and the deflated Sharpe. The trailing factors
    are fitted once and shared by the run and every sensitivity variant (results are
    bit-identical to fitting them per run). Sources: Politis and
    Romano (1994) for the bootstrap, Bailey and Lopez de Prado (2014) for the deflated
    Sharpe.

    ``deadline`` is an optional ``time.monotonic()`` instant (:mod:`backtestlab.deadline`)
    handed to the run and to every stage: checked before each formula node, each chunk of
    bootstrap paths, each random strategy and each sensitivity variant, so the report
    stops within about one step of it. ``None`` checks nothing and changes no number.

    Raises
    ------
    ValueError
        If ``n_bootstrap`` or ``n_random`` is not an int from 1 to 1,000 (a bool is not).
    RunTimeout
        If ``deadline`` passes before the report is done; nothing partial is returned.
    """
    _check_count("n_bootstrap", n_bootstrap, MAX_PATHS)
    _check_count("n_random", n_random, MAX_SHIFTS)
    children = [int(c.generate_state(1)[0]) for c in np.random.SeedSequence(seed).spawn(4)]
    seeds, shift_int = children[:3], children[3]

    check_deadline(deadline)
    shared = shared_factors(
        market, settings, deadline=deadline
    )  # fitted once, for the run and 27 variants
    result = run_shared(market, settings, shared, deadline=deadline)
    summary = split_metrics(result)
    start = live_start(result.positions)
    live = np.isfinite(result.pnl)
    live[: len(live) if start is None else start] = False
    before = np.array([day < settings.split for day in result.days], dtype=bool)
    masks: tuple[NDArray[np.bool_], ...] = (live & before, live & ~before, live)
    boots = tuple(
        bootstrap(
            result.pnl[mask],
            tuple(d for d, keep in zip(result.days, mask, strict=True) if keep),
            n_paths=n_bootstrap,
            seed=s,
            deadline=deadline,
        )
        for mask, s in zip(masks, seeds, strict=True)
    )
    random = random_shifts(result, market, n_shifts=n_random, seed=shift_int, deadline=deadline)
    deflated = deflated_sharpe(result.pnl[masks[0]], attempts)
    sens = sensitivity(market, settings, shared, deadline=deadline)
    judged = verdict(
        summary.in_sample.sharpe,
        summary.out_of_sample.sharpe,
        random.share_out_of_sample,
        deflated,
    )
    return LuckReport(
        result=result,
        metrics=summary,
        bootstrap=(boots[0], boots[1], boots[2]),
        random=random,
        deflated=deflated,
        sensitivity=sens,
        verdict=judged,
        seed=seed,
    )
