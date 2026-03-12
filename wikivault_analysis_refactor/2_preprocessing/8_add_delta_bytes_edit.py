#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd


def add_delta_bytes(
    revisions_parquet: str,
    output_parquet: str,
    bytes_col: str = "bytes",
) -> None:
    print(f"Loading revisions parquet: {revisions_parquet}")
    df = pd.read_parquet(revisions_parquet)

    required_cols = ["rev_id", "parent_id", bytes_col]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # Make sure IDs are numeric
    df["rev_id"] = pd.to_numeric(df["rev_id"], errors="coerce").astype("Int64")
    df["parent_id"] = pd.to_numeric(df["parent_id"], errors="coerce").astype("Int64")
    df[bytes_col] = pd.to_numeric(df[bytes_col], errors="coerce")

    # Build revision -> bytes lookup
    parent_lookup = (
        df[["rev_id", bytes_col]]
        .rename(columns={
            "rev_id": "parent_id",
            bytes_col: "parent_bytes",
        })
        .drop_duplicates(subset=["parent_id"])
    )

    print("Merging parent revision bytes ...")
    out = df.merge(parent_lookup, on="parent_id", how="left")

    # Creation edit: parent_id is null -> parent_bytes = 0
    # Missing parent row also falls back to 0
    out["parent_bytes"] = out["parent_bytes"].fillna(0)

    print("Computing delta_bytes ...")
    out["delta_bytes"] = out[bytes_col].fillna(0) - out["parent_bytes"]

    # Optional: cast to integer if you want
    out["delta_bytes"] = out["delta_bytes"].astype("int64")

    print(f"Saving to: {output_parquet}")
    out.to_parquet(output_parquet, index=False, compression="zstd")
    print("Done! ✅")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--revisions-parquet", required=True, help="Input revisions parquet")
    ap.add_argument("--output", required=True, help="Output parquet path")
    args = ap.parse_args()

    add_delta_bytes(
        revisions_parquet=args.revisions_parquet,
        output_parquet=args.output,
    )