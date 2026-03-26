#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import pandas as pd


REQUIRED_COLUMNS = ["day", "title", "views"]


def find_monthly_parquet_files(base_dir: Path) -> List[Path]:
    """
    Expected structure:
      base_dir/
        202407/
          monthly/
            2024-07.parquet
        202408/
          monthly/
            2024-08.parquet
        ...
    """
    files = sorted(base_dir.glob("*/monthly/*.parquet"))
    return [p for p in files if p.is_file()]


def validate_monthly_file(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    # Keep only expected columns for consistency
    df = df[REQUIRED_COLUMNS].copy()

    # Normalize dtypes
    df["day"] = df["day"].astype(str)
    df["title"] = df["title"].astype(str)
    df["views"] = pd.to_numeric(df["views"], errors="raise").astype("int64")

    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--base-dir",
        required=True,
        help="Base directory containing monthly subfolders, e.g. data/1_raw/pageviews",
    )
    ap.add_argument(
        "--output-path",
        required=True,
        help="Output parquet path, e.g. data/1_raw/pageviews/daily_pageviews_all.parquet",
    )
    ap.add_argument(
        "--deduplicate",
        action="store_true",
        help=(
            "If set, group by (day, title) and sum views. "
            "Useful only if you suspect duplicate month files or overlapping ranges."
        ),
    )
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    output_path = Path(args.output_path)

    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")

    monthly_files = find_monthly_parquet_files(base_dir)
    if not monthly_files:
        raise FileNotFoundError(f"No monthly parquet files found under: {base_dir}")

    print(f"Found {len(monthly_files):,} monthly parquet files")
    for p in monthly_files:
        print(f"  - {p}")

    dfs = []
    total_rows_before = 0

    for path in monthly_files:
        df = validate_monthly_file(path)
        total_rows_before += len(df)
        dfs.append(df)

    merged = pd.concat(dfs, ignore_index=True)

    if args.deduplicate:
        merged = (
            merged.groupby(["day", "title"], as_index=False)["views"]
            .sum()
            .sort_values(["day", "title"])
            .reset_index(drop=True)
        )
    else:
        merged = merged.sort_values(["day", "title"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)

    print()
    print("Merge complete")
    print(f"Rows before merge: {total_rows_before:,}")
    print(f"Rows after merge:  {len(merged):,}")
    print(f"Unique days:       {merged['day'].nunique():,}")
    print(f"Output written to: {output_path}")


if __name__ == "__main__":
    main()