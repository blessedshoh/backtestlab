"""The built wheel ships the bundled history, so an installed API can load it.

Opt-in, because building runs pip and fetches the build backend: ``pytest -m slow``.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.slow
def test_wheel_ships_the_history(tmp_path: Path) -> None:
    subprocess.run(  # noqa: S603 (fixed arguments: this interpreter's pip on this repo)
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            str(ROOT),
            "--no-deps",
            "-q",
            "--disable-pip-version-check",
            "-w",
            str(tmp_path),
        ],
        check=True,
        timeout=600,
    )
    wheels = list(tmp_path.glob("backtestlab-*.whl"))
    assert len(wheels) == 1, wheels
    with zipfile.ZipFile(wheels[0]) as wheel:
        names = wheel.namelist()
    assert "backtestlab/data/history.npz" in names
    assert "backtestlab/service.py" in names
