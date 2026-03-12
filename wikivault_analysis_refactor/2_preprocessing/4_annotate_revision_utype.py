#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import pandas as pd


def classify_user_type(user_id, is_bot) -> int:
    """
    0 = anonymous / not logged in
    1 = bot
    2 = logged-in human
    """
    if pd.isna(user_id):
        return 0
    if pd.notna(is_bot) and int(is_bot) == 1:
        return 1
    return 2


def annotate_revision_user_type(
    revisions_parquet: str,
    user_attrs_parquet: str,
    output_parquet: str,
) -> None:
    print("Loading revisions parquet ...")
    revisions = pd.read_parquet(revisions_parquet)

    if "user_id" not in revisions.columns:
        raise ValueError("revisions parquet must contain 'user_id' column.")

    print("Loading user attributes parquet ...")
    user_attrs = pd.read_parquet(user_attrs_parquet, columns=["user_id", "is_bot"])

    user_attrs = user_attrs.drop_duplicates(subset=["user_id"]).copy()
    user_attrs["user_id"] = user_attrs["user_id"].astype("Int64")

    revisions["user_id"] = revisions["user_id"].astype("Int64")

    print("Merging bot flag onto revisions ...")
    merged = revisions.merge(user_attrs, on="user_id", how="left", suffixes=("", "_user"))

    merged["user_type"] = merged.apply(
        lambda row: classify_user_type(row["user_id"], row["is_bot"]),
        axis=1
    ).astype("int8")

    # optional readable label
    # merged["user_type_label"] = merged["user_type"].map({
    #     0: "anonymous",
    #     1: "bot",
    #     2: "logged_in_human",
    # })

    print(f"Saving to {output_parquet} ...")
    merged.to_parquet(output_parquet, index=False, compression="zstd")
    print("Done! ✅")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--revisions-parquet", required=True, help="Path to revisions_with_wikivault.parquet")
    ap.add_argument("--user-attrs-parquet", required=True, help="Path to user_attributes.parquet")
    ap.add_argument("--output", required=True, help="Output parquet path")

    args = ap.parse_args()

    annotate_revision_user_type(
        revisions_parquet=args.revisions_parquet,
        user_attrs_parquet=args.user_attrs_parquet,
        output_parquet=args.output,
    )