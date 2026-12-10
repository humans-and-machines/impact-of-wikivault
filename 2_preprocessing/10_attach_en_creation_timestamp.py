#!/usr/bin/env python3

import argparse
import pandas as pd


def attach_en_creation(page_parquet, lookup_parquet, output_parquet):

    page_df = pd.read_parquet(page_parquet)
    lookup = pd.read_parquet(lookup_parquet)

    lookup = lookup[["en_page_id", "en_page_creation_timestamp"]]

    page_df = page_df.merge(
        lookup,
        on="en_page_id",
        how="left"
    )

    page_df.to_parquet(output_parquet, index=False)


def main():

    ap = argparse.ArgumentParser()
    ap.add_argument("--page-parquet", required=True)
    ap.add_argument("--lookup-parquet", required=True)
    ap.add_argument("--output", required=True)

    args = ap.parse_args()

    attach_en_creation(
        args.page_parquet,
        args.lookup_parquet,
        args.output
    )


if __name__ == "__main__":
    main()