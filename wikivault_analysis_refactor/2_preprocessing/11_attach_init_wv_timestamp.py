#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import pandas as pd


def build_initial_wv_edit_lookup(
    revisions: pd.DataFrame,
) -> pd.DataFrame:
    """
    From revisions DF, compute the earliest WikiVault edit timestamp per page.

    Returns a dataframe with:
        [page_id, initial_wv_edit_timestamp]
    """

    # WikiVault-edited revisions only
    wv_revisions = revisions[revisions["is_wikivault"] == True].copy()

    # Keep only needed columns
    wv_revisions = wv_revisions[["page_id", "timestamp"]].copy()

    # Earliest WV edit timestamp per page
    lookup = (
        wv_revisions.groupby("page_id", as_index=False)["timestamp"]
        .min()
        .rename(columns={"timestamp": "initial_wv_edit_timestamp"})
    )

    return lookup


def attach_initial_wv_edit_timestamp(
    page_attributes_path: Path,
    revisions_path: Path,
    output_path: Path,
):
    """
    Attach initial_wv_edit_timestamp to page_attributes parquet.
    """

    page_df = pd.read_parquet(page_attributes_path)
    revisions = pd.read_parquet(revisions_path)

    lookup = build_initial_wv_edit_lookup(
        revisions=revisions,
    )

    out = page_df.merge(
        lookup,
        on="page_id",
        how="left",
    )

    out.to_parquet(output_path, index=False)

    print(f"Saved: {output_path}")
    print(f"Rows in page_df: {len(page_df):,}")
    print(f"Rows in output : {len(out):,}")
    print(f"Pages with initial WV edit timestamp: {out['initial_wv_edit_timestamp'].notna().sum():,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--page-attributes-parquet",
        required=True,
        help="Path to page_attributes.parquet",
    )
    ap.add_argument(
        "--revisions-parquet",
        required=True,
        help="Path to revisions parquet containing page_id, revision timestamp, and WV indicator",
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Path to output parquet",
    )
    args = ap.parse_args()

    attach_initial_wv_edit_timestamp(
        page_attributes_path=Path(args.page_attributes_parquet),
        revisions_path=Path(args.revisions_parquet),
        output_path=Path(args.output),
    )


if __name__ == "__main__":
    main()