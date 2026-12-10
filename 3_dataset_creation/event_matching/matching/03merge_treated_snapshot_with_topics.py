#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge topic features onto treated_event_snapshot_pre4.parquet

Example
-------
python 3_dataset_creation/merge_treated_snapshot_with_topics.py \
    --treated-snapshot ../data/3_analysis/labor/treated_event_snapshot_pre4.parquet \
    --topic-features ../data/3_analysis/quasi_exp/wv_page_topic_feature_table.parquet \
    --output ../data/3_analysis/quasi_exp/treated_event_snapshot_pre4_with_topics.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


TOPIC_COLS = [
    "page_id",
    "STEM",
    "Culture",
    "Geography",
    "History_and_Society",
    "top_macro_topic",
]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--treated-snapshot",
        required=True,
    )

    parser.add_argument(
        "--topic-features",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    args = parser.parse_args()

    # ------------------------------------------------------------
    # Load
    # ------------------------------------------------------------

    treated = pd.read_parquet(args.treated_snapshot)

    topic_df = pd.read_parquet(args.topic_features)

    print("\n=== Loaded tables ===")
    print(f"treated rows: {len(treated):,}")
    print(f"treated unique page_ids: {treated['page_id'].nunique():,}")

    print(f"\ntopic rows: {len(topic_df):,}")
    print(f"topic unique page_ids: {topic_df['page_id'].nunique():,}")

    # ------------------------------------------------------------
    # Keep only topic columns
    # ------------------------------------------------------------

    missing_cols = [
        c for c in TOPIC_COLS
        if c not in topic_df.columns
    ]

    if missing_cols:
        raise ValueError(
            f"Missing topic columns: {missing_cols}"
        )

    topic_df = topic_df[TOPIC_COLS].copy()

    # ------------------------------------------------------------
    # Deduplicate topic table
    # ------------------------------------------------------------

    before = len(topic_df)

    topic_df = topic_df.drop_duplicates("page_id")

    after = len(topic_df)

    print("\n=== Topic deduplication ===")
    print(f"before: {before:,}")
    print(f"after : {after:,}")

    # ------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------

    merged = treated.merge(
        topic_df,
        on="page_id",
        how="left",
        validate="m:1",
    )

    # ------------------------------------------------------------
    # Sanity checks
    # ------------------------------------------------------------

    print("\n=== Merge sanity check ===")
    print(f"merged rows: {len(merged):,}")
    print(f"merged unique page_ids: {merged['page_id'].nunique():,}")

    print("\n=== Topic missingness ===")

    for col in TOPIC_COLS[1:]:
        missing_share = merged[col].isna().mean()

        print(
            f"{col:<30} missing_share={missing_share:.4f}"
        )

    print("\n=== Top macro topic distribution ===")

    dist = (
        merged["top_macro_topic"]
        .value_counts(dropna=False)
        .rename_axis("top_macro_topic")
        .reset_index(name="n_rows")
    )

    dist["share"] = dist["n_rows"] / len(merged)

    print(dist.to_string(index=False))

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------

    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    merged.to_parquet(output_path, index=False)

    print("\n=== Saved merged table ===")
    print(output_path)

    print("\nDone.")


if __name__ == "__main__":
    main()