#!/usr/bin/env python3
"""Merge per-subject arXiv CSV files and deduplicate cross-listed papers.

A paper listed in several subjects appears in several input files. The files
are read in the order given, and the first row seen for each arXiv ID is kept.
Rows whose `published` date is outside the study period are dropped.

Usage:
  python arxiv_paper/merge_dedup.py \
    --inputs arxiv_cs_AI.csv arxiv_cs_CL.csv arxiv_cs_CV.csv arxiv_cs_CY.csv arxiv_cs_LG.csv \
    --output arxiv_cs_dedup_20230101_20260331.csv

Only the Python standard library is used.
"""

from __future__ import annotations

import argparse
import csv
import sys
from datetime import datetime, timezone
from pathlib import Path

EMPTY_AFFILIATIONS = {"N/A", "null"}


def parse_published(value: str) -> datetime:
    """Parse the timestamp formats found in the source files."""
    text = value.strip().replace("Z", "+00:00").replace(" ", "T", 1)
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def merge(inputs: list[Path], start: str, end: str) -> tuple[list[str], list[dict], dict]:
    kept: dict[str, dict] = {}
    fieldnames: list[str] = []
    stats = {"rows_read": 0, "rows_in_period": 0, "per_file": {}}

    for path in inputs:
        in_period = 0
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for name in reader.fieldnames or []:
                if name not in fieldnames:
                    fieldnames.append(name)
            for row in reader:
                stats["rows_read"] += 1
                if not start <= row["published"][:10] <= end:
                    continue
                in_period += 1
                if row["id"] in kept:
                    continue
                if row.get("affiliations", "").strip() in EMPTY_AFFILIATIONS:
                    row["affiliations"] = ""
                kept[row["id"]] = row
        stats["per_file"][path.name] = in_period
        stats["rows_in_period"] += in_period

    rows = sorted(kept.values(), key=lambda r: parse_published(r["published"]), reverse=True)
    return fieldnames, rows, stats


def main() -> None:
    csv.field_size_limit(sys.maxsize)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", nargs="+", type=Path, required=True,
                        help="Per-subject CSV files, in the order used for deduplication")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-date", default="2023-01-01")
    parser.add_argument("--end-date", default="2026-03-31")
    args = parser.parse_args()

    fieldnames, rows, stats = merge(args.inputs, args.start_date, args.end_date)

    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"rows read:          {stats['rows_read']:,}")
    for name, count in stats["per_file"].items():
        print(f"  in period, {name}: {count:,}")
    print(f"rows in period:     {stats['rows_in_period']:,}")
    print(f"unique papers kept: {len(rows):,}")
    print(f"written to:         {args.output}")


if __name__ == "__main__":
    main()
