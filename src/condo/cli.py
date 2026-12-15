"""Command line: load data into the local store."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import demo, transactions, ura
from .transactions import Source


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="condo")
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-ura", help="download 5 years of transactions from the URA API")
    fetch.add_argument("--access-key", default=os.environ.get("URA_ACCESS_KEY"))

    imp = sub.add_parser("import-csv", help="import a URA transactions CSV export")
    imp.add_argument("path")

    sub.add_parser("demo", help="load synthetic demo data")
    sub.add_parser("status", help="show what is in the local store")

    args = parser.parse_args(argv)
    if args.command == "fetch-ura":
        if not args.access_key:
            parser.error("pass --access-key or set URA_ACCESS_KEY")
        df = ura.fetch_all(args.access_key, progress=lambda b: print(f"batch {b}/4", file=sys.stderr))
        store = transactions.save(df, Source.URA)
    elif args.command == "import-csv":
        imported = transactions.import_once(Path(args.path).read_bytes(), ura.read_csv)
        print("already imported, nothing changed" if imported is None else f"imported {imported:,} rows", file=sys.stderr)
        store = transactions.load()
    elif args.command == "demo":
        store = transactions.save(demo.generate(), Source.DEMO)
    else:
        store = transactions.load()
    counts = store.groupby("source").size().to_dict() if len(store) else {}
    print(f"{len(store):,} transactions in {transactions.store_path()} {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
