#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
from pathlib import Path

import pandas as pd


TEMP_ACCOUNT_PATTERN = re.compile(r"^~20\d{2}-")


def main():
    parser = argparse.ArgumentParser(
        description="Remove Wikimedia temporary-account rows from user_attributes parquet."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input user_attributes parquet",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output cleaned user_attributes parquet",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print(f"Loading: {input_path}")
    df = pd.read_parquet(input_path)

    if "user_name" not in df.columns:
        raise ValueError("Column 'user_name' not found in input parquet.")

    temp_mask = df["user_name"].astype("string").str.match(TEMP_ACCOUNT_PATTERN, na=False)

    print(f"Rows before: {len(df):,}")
    print(f"Temporary-account rows to remove: {temp_mask.sum():,}")

    cleaned = df.loc[~temp_mask].copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_parquet(output_path, index=False, compression="zstd")

    print(f"Rows after: {len(cleaned):,}")
    print(f"Saved cleaned parquet to: {output_path}")


if __name__ == "__main__":
    main()