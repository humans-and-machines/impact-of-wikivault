#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import pandas as pd


def build_page_updates_from_revisions(revisions: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute only the page-level columns affected by updated user classification:
    - nonbot_edit_count
    - bot_edit_count
    - logged_in_nonbot_editor_count
    """
    required_cols = ["page_id", "user_id", "is_bot", "user_type"]
    missing_cols = [c for c in required_cols if c not in revisions.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in revisions parquet: {missing_cols}")

    df = revisions.copy()

    # Clean is_bot just in case
    # df["is_bot"] = (
    #     df["is_bot"]
    #     .fillna(0.0)
    #     .map({0.0: False, 1.0: True, 0: False, 1: True, False: False, True: True})
    #     .astype("boolean")
    # )

    # nonbot / bot edit counts
    page_counts = df.groupby("page_id", as_index=False).agg(
        nonbot_edit_count=("is_bot", lambda s: (s == False).sum()),
        bot_edit_count=("is_bot", lambda s: (s == True).sum()),
    )

    # distinct logged-in non-bot editors per page
    logged_in_nonbot = (
        df.loc[
            (df["user_type"] == 2) & (df["is_bot"] == False) & df["user_id"].notna(),
            ["page_id", "user_id"]
        ]
        .drop_duplicates()
        .groupby("page_id", as_index=False)
        .agg(logged_in_nonbot_editor_count=("user_id", "nunique"))
    )

    updates = page_counts.merge(logged_in_nonbot, on="page_id", how="left")
    updates["logged_in_nonbot_editor_count"] = (
        updates["logged_in_nonbot_editor_count"].fillna(0).astype("Int64")
    )
    updates["nonbot_edit_count"] = updates["nonbot_edit_count"].astype("Int64")
    updates["bot_edit_count"] = updates["bot_edit_count"].astype("Int64")

    return updates


def update_page_attributes(page_df: pd.DataFrame, updates: pd.DataFrame) -> pd.DataFrame:
    """
    Overwrite only the affected columns in page_attributes parquet.
    """
    result = page_df.copy()

    update_cols = [
        "nonbot_edit_count",
        "bot_edit_count",
        "logged_in_nonbot_editor_count",
    ]

    # Drop old versions of the columns
    cols_to_drop = [c for c in update_cols if c in result.columns]
    result = result.drop(columns=cols_to_drop)

    # Merge recomputed values
    result = result.merge(updates, on="page_id", how="left")

    # Fill missing pages with 0
    for col in update_cols:
        result[col] = result[col].fillna(0).astype("Int64")

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Update selected page_attributes columns from updated revisions parquet."
    )
    parser.add_argument(
        "--revisions-parquet",
        required=True,
        help="Path to updated revisions parquet"
    )
    parser.add_argument(
        "--page-attributes-parquet",
        required=True,
        help="Path to existing page_attributes parquet"
    )
    parser.add_argument(
        "--output-parquet",
        required=True,
        help="Path to output updated page_attributes parquet"
    )
    args = parser.parse_args()

    revisions_path = Path(args.revisions_parquet)
    page_attrs_path = Path(args.page_attributes_parquet)
    output_path = Path(args.output_parquet)

    print(f"Loading revisions: {revisions_path}")
    revisions = pd.read_parquet(revisions_path)

    print(f"Loading page attributes: {page_attrs_path}")
    page_df = pd.read_parquet(page_attrs_path)

    print("Recomputing affected page-level columns...")
    updates = build_page_updates_from_revisions(revisions)

    print("Updating page attributes...")
    result = update_page_attributes(page_df, updates)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)

    print(f"Saved updated page attributes to: {output_path}")

    print("\nSanity checks:")
    print(result[
        ["page_id", "nonbot_edit_count", "bot_edit_count", "logged_in_nonbot_editor_count"]
    ].head())

    print("\nNull counts:")
    print(result[
        ["nonbot_edit_count", "bot_edit_count", "logged_in_nonbot_editor_count"]
    ].isna().sum())


if __name__ == "__main__":
    main()