# backtestlab -- engineering contract

A rates backtester on top of `bondlab`. **A wrong number is worse than a missing one.**
The shared invariants (dependency floor, `mypy --strict` with no ignores, frozen dataclasses,
`datetime.date`, actionable errors, cited formulas, TDD) are in `bondlab/CLAUDE.md`
(sibling repo `../bondlab/CLAUDE.md`) and apply here unchanged. This file restates what binds
this repo.

## Rules

- MIT, Copyright (c) 2026 Shohruh; same text as `bondlab/LICENSE`.
- Runtime dependencies: `numpy>=2.1`, `scipy>=1.14.1`, `bondlab` (pinned to the v0.3.2 tag).
  Nothing else without the owner's sign-off.
- `mypy --strict`, no `# type: ignore`, no overrides. `[tool.mypy]` and `[tool.ruff]` are bondlab's.
- Value objects are `@dataclass(frozen=True, slots=True)`; dates are `datetime.date`.
- No `utils.py`, `helpers.py`, `misc.py` or `common.py`.
- Errors name the offending values. Each public function's docstring states its formula and
  cites a source. Tests take expected values from closed forms, hand-worked cases or
  properties, never from the implementation's own output.
- No network access inside `src/backtestlab/`. Only `scripts/build_history.py` downloads.
- Never `eval`, `exec` or `compile` formula text. Limits: 500 characters, 200 nodes, nesting
  depth 50; window arguments are integer literals from 1 to 2520.
- Universe: `("3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr")`. Curves use
  bondlab's `MonotoneConvex`.
- Book: total absolute DV01 of $10,000 per bp; delay 1 by default.
- P/L indexing: r(d) is the return from the close of d to the close of d+1; the `returns`
  field on day t is r(t-1); with delay k, the position from day t's formula earns r(t+k).
- The roll is not charged. Costs are `cost_bp * sum|dDV01|` on the day the position changes.
- Hedges use the selected maturities only: `parallel` needs at least 2; `parallel_slope` needs
  at least 3, PCA on a trailing 250-day window refitted on the first stored day of each month.
- Public repo: no exports, generated SQL, the owner's email, or real firms or people.
- Owner's explicit OK before creating the GitHub repo, and before each push or merge.

## Commands

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python -m mypy
.venv/Scripts/python -m ruff check .
```
