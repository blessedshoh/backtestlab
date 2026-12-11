# backtestlab

A typed rates backtester built on [bondlab](https://github.com/blessedshoh/bondlab): formula-driven
signals on the U.S. Treasury par curve, DV01-sized books, and curve hedges.

Work in progress (stage 1). Treasury par yields are public-domain data.

## Development

```bash
.venv/Scripts/python -m pytest
.venv/Scripts/python -m mypy
.venv/Scripts/python -m ruff check .
```

Licensed under the MIT licence.
