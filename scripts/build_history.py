"""Build (or extend) the bundled returns history from the Treasury's yearly CSV files.

    python scripts/build_history.py [--from 1990] [--to YEAR] [--out PATH]

This is the only code in the repository that touches the network. With an existing
``--out`` file it downloads only the years from that file's last day and appends, instead
of rebuilding.
"""

import argparse
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

from bondlab.data.treasury import TreasuryDay, parse_treasury_csv

from backtestlab.market import build_history, extend_history
from backtestlab.storage import load_history, save_history

_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "daily-treasury-rates.csv/{year}/all?type=daily_treasury_yield_curve"
    "&field_tdr_date_value={year}&page&_format=csv"
)
_TIMEOUT_SECONDS = 60
_DEFAULT_OUT = (
    Path(__file__).resolve().parent.parent / "src" / "backtestlab" / "data" / "history.npz"
)


def fetch_year(year: int) -> tuple[TreasuryDay, ...]:
    """Download and parse one year's CSV; return its days oldest first."""
    url = _URL.format(year=year)
    try:
        with urllib.request.urlopen(url, timeout=_TIMEOUT_SECONDS) as response:  # noqa: S310
            text = response.read().decode("utf-8-sig")
        days = parse_treasury_csv(text)
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        msg = f"could not fetch the Treasury yield curve for {year} from {url}: {error}"
        raise SystemExit(msg) from error
    return tuple(sorted(days, key=lambda d: d.day))


def main(argv: list[str] | None = None) -> None:
    """Download the years, build or extend the history and save it."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="first", type=int, default=1990, help="first year")
    parser.add_argument(
        "--to", dest="last", type=int, default=datetime.now(tz=UTC).year, help="last year"
    )
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT, help="output .npz path")
    args = parser.parse_args(argv)
    if args.first > args.last:
        parser.error(f"--from {args.first} is after --to {args.last}")

    existing = load_history(args.out) if args.out.exists() else None
    start = args.first
    if existing is not None:
        if args.first > existing.days[-1].year:
            parser.error(
                f"--from {args.first} is later than the last year of {args.out} "
                f"({existing.days[-1]}); extending from there would skip the years in between"
            )
        start = existing.days[-1].year
        print(f"extending {args.out}: it ends on {existing.days[-1]}")

    days: list[TreasuryDay] = []
    for year in range(start, args.last + 1):
        began = time.perf_counter()
        fetched = fetch_year(year)
        if existing is not None:
            fetched = tuple(d for d in fetched if d.day > existing.days[-1])
        days.extend(fetched)
        print(f"{year}: {len(fetched)} days ({time.perf_counter() - began:.1f}s)", flush=True)

    if existing is not None and not days:
        print("already up to date; nothing written")
        return
    if not days:
        msg = f"no days found for {args.first}..{args.last}"
        raise SystemExit(msg)
    began = time.perf_counter()
    history = build_history(days) if existing is None else extend_history(existing, days)
    print(f"built {len(days)} days in {time.perf_counter() - began:.1f}s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_history(history, args.out)
    print(f"wrote {args.out}: {history.days[0]}..{history.days[-1]}, {len(history.days)} days")


if __name__ == "__main__":
    sys.exit(main())
