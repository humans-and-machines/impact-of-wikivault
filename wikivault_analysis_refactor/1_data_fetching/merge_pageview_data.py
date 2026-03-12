#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd


def main():

    parser = argparse.ArgumentParser(
        description="Merge monthly kowiki pageview parquet files"
    )

    parser.add_argument(
        "--pageviews-dir",
        required=True,
        help="Path to pageviews directory (contains monthly folders)"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output parquet file path"
    )

    args = parser.parse_args()

    pageviews_dir = Path(args.pageviews_dir)
    output_path = Path(args.output)

    dfs = []

    for month_dir in sorted(pageviews_dir.iterdir()):

        if not month_dir.is_dir():
            continue

        parquet_path = month_dir / "daily_ko_project_views.parquet"

        if parquet_path.exists():
            print(f"Reading: {parquet_path}")
            df = pd.read_parquet(parquet_path)
            dfs.append(df)

    if not dfs:
        raise ValueError("No parquet files found.")

    print("Concatenating dataframes...")
    full_df = pd.concat(dfs, ignore_index=True)

    print(f"Saving to: {output_path}")
    full_df.to_parquet(output_path, index=False)

    print(f"Done. Total rows: {len(full_df)}")


if __name__ == "__main__":
    main()