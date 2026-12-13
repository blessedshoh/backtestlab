"""Every walkthrough notebook runs from top to bottom without an error.

Opt-in, because it reads the full bundled history and takes a while:
``pytest -m walkthroughs``. Skipped when the ``walkthroughs`` dependency group (nbclient,
nbformat, ipykernel, matplotlib) is not installed.
"""

from pathlib import Path

import pytest

WALKTHROUGHS = Path(__file__).resolve().parent.parent / "walkthroughs"
NOTEBOOKS = (
    "01_data_and_returns.ipynb",
    "02_formula_parser.ipynb",
    "03_backtest_and_traps.ipynb",
    "04_bootstrap_and_random_strategies.ipynb",
    "05_deflated_sharpe_and_sensitivity.ipynb",
)
CELL_TIMEOUT_SECONDS = 900


@pytest.mark.walkthroughs
# On Windows, pyzmq warns that asyncio's default (Proactor) loop lacks add_reader and starts a
# helper thread instead; harmless, but `filterwarnings = error` would turn it into a failure.
@pytest.mark.filterwarnings("ignore:Proactor event loop does not implement add_reader")
@pytest.mark.parametrize("name", NOTEBOOKS)
def test_notebook_runs_without_error(name: str) -> None:
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    pytest.importorskip("matplotlib")
    pytest.importorskip("ipykernel")
    path = WALKTHROUGHS / name
    assert path.is_file(), f"{path} is missing"
    notebook = nbformat.read(path, as_version=4)
    client = nbclient.NotebookClient(
        notebook,
        timeout=CELL_TIMEOUT_SECONDS,
        kernel_name="python3",
        resources={"metadata": {"path": str(WALKTHROUGHS)}},
    )
    client.execute()  # raises CellExecutionError, naming the cell, on any error
    errors = [
        output
        for cell in notebook.cells
        if cell.cell_type == "code"
        for output in cell.get("outputs", [])
        if output.get("output_type") == "error"
    ]
    assert not errors, errors
