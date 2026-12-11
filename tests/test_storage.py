"""Saving, loading and the bundled history file."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from backtestlab import storage
from backtestlab.market import MarketHistory
from backtestlab.storage import bundled_history, load_history, save_history

SameHistory = Callable[[MarketHistory, MarketHistory], None]


def test_round_trip(small_market: MarketHistory, tmp_path: Path, assert_same: SameHistory) -> None:
    path = tmp_path / "h.npz"
    save_history(small_market, path)
    assert_same(load_history(path), small_market)


def test_header_is_kept(small_market: MarketHistory, tmp_path: Path) -> None:
    path = tmp_path / "h.npz"
    save_history(small_market, path)
    with np.load(path, allow_pickle=False) as stored:
        header = json.loads(str(stored["header"]))
    assert header == {
        "source": small_market.source,
        "method": "MonotoneConvex",
        "first": "2026-12-07",
        "last": "2026-12-14",
        "format": 1,
    }


def test_unknown_format_is_rejected_by_name(small_market: MarketHistory, tmp_path: Path) -> None:
    path = tmp_path / "h.npz"
    save_history(small_market, path)
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    header = json.loads(str(arrays["header"]))
    header["format"] = 7
    arrays["header"] = np.array(json.dumps(header))
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="format 7"):
        load_history(path)


def test_header_disagreeing_with_the_days_is_rejected(
    small_market: MarketHistory, tmp_path: Path
) -> None:
    path = tmp_path / "h.npz"
    save_history(small_market, path)
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    header = json.loads(str(arrays["header"]))
    header["last"] = "2026-12-11"
    arrays["header"] = np.array(json.dumps(header))
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="2026-12-11"):
        load_history(path)


def test_missing_bundled_file_names_the_path_and_the_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(storage, "_DATA_FILE", "absent-history.npz")
    with pytest.raises(FileNotFoundError) as error:
        bundled_history()
    assert "absent-history.npz" in str(error.value)
    assert "scripts/build_history.py" in str(error.value)
