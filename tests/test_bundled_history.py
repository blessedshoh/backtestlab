"""Sanity checks on the committed history file, ``backtestlab/data/history.npz``.

The file is part of the product, so these run on it whenever the suite runs and fail (not
skip) when it is missing. They gate a rebuild before it is committed: a defect in the
returns (such as D1, a month-end coupon error) shows up here as a number out of range.
"""

from datetime import date
from importlib import resources

import numpy as np
import pytest

from backtestlab.market import MarketHistory
from backtestlab.storage import bundled_history
from backtestlab.universe import UNIVERSE

FIRST_DAY = date(1990, 1, 2)  # the first day of the Treasury's daily par yield series
MAX_BYTES = 5_000_000
TEN_YEAR = UNIVERSE.index(next(t for t in UNIVERSE if t.label == "10 Yr"))
# |carry_roll| <= CARRY_BOUND days of accrual at the day's highest par yield (see below).
CARRY_BOUND = 3.0


@pytest.fixture(scope="module")
def bundled() -> MarketHistory:
    return bundled_history()


def test_file_is_small() -> None:
    resource = resources.files("backtestlab") / "data" / "history.npz"
    with resources.as_file(resource) as path:
        assert path.stat().st_size < MAX_BYTES


def test_starts_on_the_first_day_of_the_series(bundled: MarketHistory) -> None:
    assert bundled.days[0] == FIRST_DAY


def test_no_row_is_missing_but_the_last(bundled: MarketHistory) -> None:
    """Every stored day has a return for some tenor, a DV01 and a funding leg.

    The last row is unknown (tomorrow). ``carry_roll`` and ``rates`` are not checked: a
    re-dated curve that raised a floating-point error leaves a whole row of them ``nan``
    on purpose (1990-03-01, ``test_unsound_rolled_curve_gives_nan_not_garbage``).
    """
    for name in ("total", "dv01"):
        array = getattr(bundled, name)
        assert np.isnan(array[-1]).all(), name
        empty = np.flatnonzero(np.isnan(array[:-1]).all(axis=1))
        assert empty.size == 0, (name, [str(bundled.days[i]) for i in empty[:10]])
    assert np.isfinite(bundled.funding[:-1]).all()


# Rows whose carry_roll or rates are nan in every tenor, besides the last (tomorrow
# unknown): 1990-03-01 -> 03-02, whose re-dated curve (3 Yr = 5 Yr = 8.53 %) raises
# "invalid value" in MonotoneConvex, so the curve is unsound for every bond (F2). Any
# other such row is a new curve failure to look at, not noise to accept.
ALL_NAN_CARRY_DAYS = (date(1990, 3, 1),)


def test_rows_without_any_carry_are_the_documented_ones(bundled: MarketHistory) -> None:
    """``carry_roll`` or ``rates`` is ``nan`` in a whole row only on the listed days."""
    for name in ("carry_roll", "rates"):
        array = getattr(bundled, name)
        assert np.isnan(array[-1]).all(), name
        empty = [bundled.days[i] for i in np.flatnonzero(np.isnan(array[:-1]).all(axis=1))]
        assert tuple(empty) == ALL_NAN_CARRY_DAYS, (name, [str(day) for day in empty[:10]])


def test_ten_year_mean_daily_return_is_small(bundled: MarketHistory) -> None:
    """A daily mean of 0.1 % would be about 29 % a year: no Treasury note earns that."""
    mean = float(np.nanmean(bundled.total[:-1, TEN_YEAR]))
    assert -0.001 <= mean <= 0.001, mean


def test_carry_roll_is_a_few_days_of_accrual(bundled: MarketHistory) -> None:
    """On an unchanged curve a bond earns about the forward rates over its flows.

    So ``|carry_roll|`` over a gap of ``n`` calendar days is a few times ``y_max n / 365``,
    one day of accrual at the day's highest par yield (forwards beyond it come from the
    slope; a cell's own yield is no scale at the short end of a steep curve: 0.01 % for
    the 3 Mo on 2008-12-22). The bound ``CARRY_BOUND = 3`` was set from the rebuilt 2012
    and 2024-2026 histories, whose largest ratios are 2.04 and 1.26, with margin; 11
    other rebuilt years (1990-1992, 2008, 2011, 2013-2015, 2020-2022) stay below 2.0. The
    D1 month-end defect broke it: 780 cells of the history built before the fix.

    Rows that start on 27 or 28 February are left out: the leap-year effects of the
    constant-maturity construction (``par_instrument``: up to about one day of coupon
    either way, documented there) reach 2.6 on those rows.
    """
    gaps = np.array([(b - a).days for a, b in zip(bundled.days, bundled.days[1:], strict=False)])
    top = np.nanmax(bundled.yields[:-1], axis=1) / 100.0
    accrual = top * gaps / 365.0
    ratio = np.abs(bundled.carry_roll[:-1]) / accrual[:, None]
    leap = np.array([d.month == 2 and d.day in (27, 28) for d in bundled.days[:-1]])
    checked = np.isfinite(ratio) & ~leap[:, None]
    over = np.argwhere(checked & (ratio > CARRY_BOUND))
    shown = [
        (str(bundled.days[d]), UNIVERSE[i].label, round(float(ratio[d, i]), 2)) for d, i in over
    ]
    assert not shown, shown[:20]
