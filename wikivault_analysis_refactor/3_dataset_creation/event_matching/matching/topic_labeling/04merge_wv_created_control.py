#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--shard-dir-glob", required=True)
    parser.add_argument("--output-feature-table", required=True)
    parser.add_argument("--output-topic-long", required=True)

    args = parser.parse_args()

    shard_dirs = sorted(Path().glob(args.shard_dir_glob))

    if not shard_dirs:
        raise ValueError(f"No shard dirs found: {args.shard_dir_glob}")

    print(f"Found {len(shard_dirs)} shard dirs")

    feature_tables = []
    topic_longs = []

    for d in shard_dirs:
        feature_path = d / "control_page_topic_feature_table.parquet"
        long_path = d / "control_page_topic_long.parquet"

        if not feature_path.exists():
            print(f"Skipping missing feature table: {feature_path}")
            continue

        ft = pd.read_parquet(feature_path)
        ft["source_shard"] = d.name
        feature_tables.append(ft)

        if long_path.exists():
            tl = pd.read_parquet(long_path)
            tl["source_shard"] = d.name
            topic_longs.append(tl)

    feature_table = pd.concat(feature_tables, ignore_index=True)

    before = len(feature_table)
    feature_table = feature_table.drop_duplicates("page_id")
    after = len(feature_table)

    print("\n=== Feature table ===")
    print(f"rows before dedup: {before:,}")
    print(f"rows after dedup : {after:,}")
    print(f"unique page_ids  : {feature_table['page_id'].nunique():,}")

    if topic_longs:
        topic_long = pd.concat(topic_longs, ignore_index=True)
        topic_long = topic_long.drop_duplicates(["page_id", "topic"])
    else:
        topic_long = pd.DataFrame()

    print("\n=== Topic coverage ===")
    print(feature_table["topic_api_ok"].value_counts(dropna=False).to_string())

    print("\n=== Top macro topic ===")
    print(feature_table["top_macro_topic"].value_counts(dropna=False).to_string())

    output_feature = Path(args.output_feature_table)
    output_feature.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_parquet(output_feature, index=False)

    output_long = Path(args.output_topic_long)
    output_long.parent.mkdir(parents=True, exist_ok=True)
    topic_long.to_parquet(output_long, index=False)

    print("\nSaved:")
    print(output_feature)
    print(output_long)


if __name__ == "__main__":
    main()