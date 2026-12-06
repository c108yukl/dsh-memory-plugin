"""Prepare an isolated read-only evaluation database from a production copy."""
from __future__ import annotations

import argparse
import shutil
import sqlite3
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source memory.db")
    parser.add_argument("destination", type=Path, help="new evaluation memory.db")
    args = parser.parse_args()
    source = args.source.resolve()
    destination = args.destination.resolve()
    if source == destination:
        parser.error("destination must differ from source")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    shutil.copy2(source, destination)
    with sqlite3.connect(destination) as conn:
        conn.execute("PRAGMA query_only=OFF")
        conn.execute("DELETE FROM meta WHERE action LIKE 'retrieval_gap%'")
        conn.execute("DELETE FROM migration_log")
        conn.commit()
    print(destination)


if __name__ == "__main__":
    main()
