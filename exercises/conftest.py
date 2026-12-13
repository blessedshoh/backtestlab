"""Point the shared tests at YOUR files instead of the engine's.

``tests/conftest.py`` gives each shared test file the engine's module as ``impl``; this
fixture, nearer to the tests, wins and gives them your module instead.
"""

from types import ModuleType

import pytest

# The backtest tests also use the small hand-built market from the engine's conftest.
from tests.conftest import small_days, small_market

from exercises import backtest, bootstrap, deflated, parser, returns

__all__ = ["impl", "small_days", "small_market"]

YOURS: dict[str, ModuleType] = {
    "test_returns": returns,
    "test_parser": parser,
    "test_backtest": backtest,
    "test_bootstrap": bootstrap,
    "test_deflated": deflated,
}


@pytest.fixture
def impl(request: pytest.FixtureRequest) -> ModuleType:
    """Return your module for the test file that asks.

    That is ``exercises/returns.py``, ``parser.py``, ``backtest.py``, ``bootstrap.py`` or
    ``deflated.py``.
    """
    name = request.module.__name__.rpartition(".")[2]
    if name not in YOURS:
        msg = f"{name} asks for `impl`, but only {sorted(YOURS)} have one"
        raise LookupError(msg)
    return YOURS[name]
