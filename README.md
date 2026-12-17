# backtestlab

A typed rates backtester built on [bondlab](https://github.com/blessedshoh/bondlab). You write a
trading rule for U.S. Treasuries as a short formula, such as `-delta(yield, 20)`, and the library
tests it on every trading day since 1990: positions in eight constant-maturity par bonds, daily
dollar P/L split into carry and rate moves, hedges against the curve's level and slope, and the
usual metrics. Nothing can see the future.

Stage 2 of 3: the library core and the luck tests (bootstrap, random strategies, deflated Sharpe,
parameter sensitivity) with a plain verdict. An API and a website come in stage 3.

## Why

- **A backtest is easy to build and easy to fake.** What matters is knowing why most
  good-looking backtests are wrong, and having the tool catch it. Every number it prints should
  be explainable, and reproducible from the library in a notebook.
- **Luck must not look like skill.** A rule that worked in one history out of a hundred, or
  was the best of two hundred tries, should be reported as such. The luck tests say so.
- **Learning while building.** Each idea gets a walkthrough notebook and an exercise, the
  maths first, then the code, then the checks.
- **Rates first,** because the Treasury's daily par yield curve is clean, free and public
  domain.

## What is here

| Folder | What it holds |
|---|---|
| `src/backtestlab/` | The library (see below). |
| `src/backtestlab/data/history.npz` | The returns of the eight maturities on every trading day since 1990, built once from the Treasury's files. |
| `scripts/build_history.py` | Downloads the Treasury's yearly files and builds or tops up `history.npz`. The only code that touches the network. |
| `tests/` | What "correct" means. Run with `pytest`. |
| `walkthroughs/` | One notebook per topic: the maths first, then the code, then the checks. |
| `exercises/` | Blank versions of core functions, one exercise per walkthrough, checked by the engine's own tests. |

| Module | What it does |
|---|---|
| `universe.py` | The eight maturities, 3 months to 10 years, and selecting them by label |
| `market.py` | One day's return of each constant-maturity par bond, split into carry and roll-down and rates; the returns matrix and how to extend it |
| `storage.py` | Saving and loading the history; `bundled_history()` |
| `formula/language.py` | Every field and operator of the formula language, in one list |
| `formula/tree.py`, `formula/parser.py` | The syntax tree, and a recursive-descent parser whose errors point at the character |
| `formula/evaluate.py` | A tree to a days x maturities array, using only data up to each day |
| `formula/words.py` | A formula read back in plain English |
| `factors.py` | Level, slope and curvature from a trailing 250-day PCA, refitted monthly |
| `hedge.py`, `sizing.py` | Removing parallel (and slope) exposure, then scaling to a $10,000 per bp book |
| `backtest.py` | The backtest loop: delay, positions, daily P/L by part, costs |
| `metrics.py` | Sharpe, drawdown, turnover, P/L by year and by part, in sample and out of sample, from the first live day |
| `luck/bootstrap.py` | The stationary bootstrap of the daily P/L, with the Politis-White block length |
| `luck/shifts.py` | Random strategies: the strategy's own positions, circularly shifted by a year or more |
| `luck/deflated.py` | The deflated Sharpe ratio for the number of tries, with skew and kurtosis |
| `luck/sensitivity.py` | The in-sample Sharpe as each of the first three numbers goes from half to double |
| `luck/verdict.py`, `luck/report.py` | The verdict's fixed rules, and `luck_report`, which runs every luck test for one set of settings |

| Walkthrough | Exercise |
|---|---|
| `01_data_and_returns.ipynb`: the Treasury data, one day's return, carry versus rates, DV01, timing | `exercises/returns.py` |
| `02_formula_parser.ipynb`: tokens, grammar, recursive descent, errors and limits, no lookahead | `exercises/parser.py` |
| `03_backtest_and_traps.ipynb`: hedging, sizing, P/L by hand, and lookahead bugs shown on purpose | `exercises/backtest.py` |
| `04_bootstrap_and_random_strategies.ipynb`: one history as one draw, i.i.d. against block resampling, the block-length rule, circularly shifted strategies | `exercises/bootstrap.py` |
| `05_deflated_sharpe_and_sensitivity.ipynb`: the best-of-N trap, skew and kurtosis, plateaus and spikes, the verdict | `exercises/deflated.py` |

## How it is checked

- Returns on hand-built curves: an unchanged curve has no rate move, a 1 bp parallel rise
  loses one DV01, a par note on a flat curve earns its coupon over a weekend.
- The formula parser: one test per kind of error with its position, and a property test that
  every tree prints and parses back to itself. Hostile text never hangs or overflows.
- No lookahead: changing any data after a day never changes a position up to that day, over
  random formulas.
- Hedged books have no factor exposure; sized books hold exactly $10,000 per bp.
- The backtest's timing on a six-day market worked by hand: delay 1 earns the day after next,
  delay 0 the next day.
- The luck tests: the block length against the AR(1) closed form and a series worked by hand;
  the deflated Sharpe against the worked example of Bailey and López de Prado (2014); on pure
  noise, the best of 10 tries passes it about as rarely as a closed form predicts; a planted
  signal is detected, and a book with perfect foresight beats its shifted copies.

## Run it

Installing the dependency groups needs pip 25.1 or later; a new virtual environment often
comes with an older pip, so upgrade it first. On Windows, clone into a short folder (such as
`C:\code`): some files inside the virtual environment have long paths, and Windows refuses
paths over 260 characters unless long paths are enabled.

```
python -m venv .venv
```

Activate it. On Windows (PowerShell):

```
.venv\Scripts\Activate.ps1
```

On Windows (cmd.exe):

```
.venv\Scripts\activate.bat
```

On macOS and Linux:

```
source .venv/bin/activate
```

Then install, and check:

```
python -m pip install --upgrade pip
python -m pip install -e . --group dev --group walkthroughs
```

```
# the library's tests
python -m pytest
# run every notebook from top to bottom
python -m pytest -m walkthroughs
python -m mypy
python -m ruff check .
```

The exercises are not part of a plain `pytest`. After filling one in:

```
# the core first
python -m pytest exercises/test_returns.py -m "not edge"
# then the edge cases
python -m pytest exercises/test_returns.py
```

To rebuild or top up the history (downloads the Treasury's yearly files):

```
python scripts/build_history.py
```

## Conventions

- Yields in the history are in percent; returns are fractions (0.001 is 0.1%); DV01 is the
  price change for 1 bp as a fraction of the price.
- Row *d* of the history is the return from the close of day *d* to the close of day *d+1*.
  With delay *k*, the position from day *t*'s formula earns the return of row *t+k*. Delay 1
  is the default; delay 0 is lookahead and exists only to show it.
- The book is $10,000 of DV01 per basis point. Costs are charged on every change in position,
  in basis points of yield: changing the DV01 held by *h* dollars per bp costs `cost_bp` times
  *h* dollars. The daily roll of the constant-maturity bonds is not charged.

## Service

`backtestlab.service` is what the website's API calls. It turns a JSON payload into the
library's settings, calls the library, and turns the result back into JSON. It computes
nothing itself.

```python
from backtestlab import bundled_history
from backtestlab.service import handle, top_up

market = bundled_history()
handle("check", {"formula": "-delta( yield ,20)"}, market)
# {"formula": "-delta(yield, 20)", "words": "minus the change in the yield over the last
#  20 days", "numbers": [{"ordinal": 0, "value": 20.0, "start": 15, "isWindow": True}],
#  "lastDay": "2026-12-11"}
```

| Route | Payload | Response |
|---|---|---|
| `language` | `{}` | `fields`, `operators`, `examples`, `tutorial`, `tenors`, `limits`, `lastDay`, and `worked`: the guide's worked example, `-delta(yield, 20)` on 2 Yr, 5 Yr and 10 Yr with the parallel hedge, on 2024-03-01 (each tenor's formula value, its position before the hedge and the position held after it). |
| `check` | `{formula}` | `formula` (rewritten with standard spacing), `words`, `numbers`, `lastDay`; or `error: {message, position, suggestion, name}` and `lastDay`, where `name` is the known field or function the error is about. |
| `run` | `{formula, tenors, hedge, costBp, delay, split, attempts: {count, sharpes}}` | `formula`, `words`, `lastDay`, `split`, `days`, `pnl` (`null` before the first live day and on the last day), `metrics`, `bootstrap` (`inSample`, `outOfSample`, `full`), `random`, `deflated`, `sensitivity`, `verdict`. |

- Responses are strict JSON: a number that is not finite is `null`, dates are `YYYY-MM-DD`,
  keys are camelCase, and each luck test's result keeps its fields and nesting.
- `run` always uses 1,000 bootstrap paths, 1,000 random strategies and seed 0. The visitor
  can't change them.
- A payload with an unknown or missing key, a wrong type or a value out of range raises
  `PayloadError`, naming the key and the value. So does a `run` formula that does not parse.
  `costBp` runs from 0 to 10 and `delay` is 0 or 1. A `null` in `attempts.sharpes` is a try
  whose Sharpe was undefined: it counts in `count` but has no value.
- `handle(..., deadline=t)` bounds a `run`: `t` is a `time.monotonic()` instant. Past it, the
  run stops within about one operator's time and raises `RunTimeout`, which is not a
  `PayloadError`. With no deadline the answer is unchanged.
- `top_up(market, body)` reads the bonds site's `/history.json` body (`tenors`, `days` and
  percent `yields`, `null` where a tenor was not published) and appends the days after the
  last stored day.

Treasury par yields are public-domain data from the U.S. Department of the Treasury.

Licence: MIT.
