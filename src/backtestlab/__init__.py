"""A typed rates backtester built on bondlab.

Everything a backtest needs is here: load the history, write a formula, run it, read the
metrics::

    from datetime import date
    from backtestlab import BacktestSettings, bundled_history, run, split_metrics

    market = bundled_history()
    settings = BacktestSettings(
        formula="-delta(yield, 20)",
        tenors=("2 Yr", "5 Yr", "10 Yr"),
        hedge="parallel",
        cost_bp=0.5,
        split=date(2010, 1, 1),
    )
    print(split_metrics(run(market, settings)).out_of_sample.sharpe)
"""

from backtestlab.backtest import BacktestResult, BacktestSettings, pnl_parts, run
from backtestlab.deadline import RunTimeout
from backtestlab.formula import FormulaError, in_words, parse
from backtestlab.guide import EXAMPLES, TUTORIAL, Example, TutorialStep
from backtestlab.hedge import HedgeMode
from backtestlab.luck import Attempts, LuckReport, luck_report
from backtestlab.market import MarketHistory
from backtestlab.metrics import Metrics, SplitMetrics, metrics, split_metrics
from backtestlab.storage import bundled_history, load_history
from backtestlab.universe import UNIVERSE, select

__all__ = [
    "EXAMPLES",
    "TUTORIAL",
    "UNIVERSE",
    "Attempts",
    "BacktestResult",
    "BacktestSettings",
    "Example",
    "FormulaError",
    "HedgeMode",
    "LuckReport",
    "MarketHistory",
    "Metrics",
    "RunTimeout",
    "SplitMetrics",
    "TutorialStep",
    "bundled_history",
    "in_words",
    "load_history",
    "luck_report",
    "metrics",
    "parse",
    "pnl_parts",
    "run",
    "select",
    "split_metrics",
]
