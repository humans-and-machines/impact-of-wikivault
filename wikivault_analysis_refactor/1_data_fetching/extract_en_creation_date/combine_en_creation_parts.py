#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--parts-dir",
        required=True,
        help="Directory containing part parquet files"
    )

    ap.add_argument(
        "--final-output",
        required=True,
        help="Final combined output file"
    )

    args = ap.parse_args()

    parts_dir = Path(args.parts_dir)
    final_output = Path(args.final_output)

    part_files = sorted(parts_dir.glob("*.parquet"))

    if not part_files:
        raise RuntimeError("No parquet parts found")

    dfs = []

    for f in part_files:
        print(f"Reading {f.name}")
        dfs.append(pd.read_parquet(f))

    df = pd.concat(dfs, ignore_index=True)

    # 안전장치 (이론상 중복 없어야 함)
    df = (
        df.groupby("en_page_id", as_index=False)
        ["en_page_creation_timestamp"]
        .min()
    )

    final_output.parent.mkdir(parents=True, exist_ok=True)

    if final_output.suffix == ".parquet":
        df.to_parquet(final_output, index=False)
    else:
        df.to_csv(final_output, index=False)

    print("Saved:", final_output)
    print("Rows:", len(df))


if __name__ == "__main__":
    main()