#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
from pathlib import Path

import pandas as pd


TEMP_ACCOUNT_PATTERN = re.compile(r"^~20\d{2}-")

def clean_is_bot(series: pd.Series) -> pd.Series:
    """
    Convert is_bot values:
    - 1.0 -> True
    - 0.0 -> False
    - NaN -> False
    Return pandas nullable boolean dtype.
    """
    return (
        series
        .fillna(0.0)
        .map({0.0: False, 1.0: True, 0: False, 1: True, False: False, True: True})
        .astype("boolean")
    )


def detect_temp_account(user_text: pd.Series) -> pd.Series:
    """
    Detect Wikimedia temporary accounts like:
    ~2025-84865
    """
    return user_text.astype("string").str.match(TEMP_ACCOUNT_PATTERN, na=False)


def recompute_user_type(df: pd.DataFrame) -> pd.DataFrame:
    """
    Recompute user_type using:
    0 = anonymous
    1 = bot
    2 = logged_in_human

    Rules:
    - temporary account => anonymous
    - missing user_id   => anonymous
    - bot               => bot
    - else              => logged_in_human
    """
    df = df.copy()

    temp_mask = detect_temp_account(df["user_text"])
    anon_mask = df["user_id"].isna() | temp_mask
    bot_mask = df["is_bot"].fillna(False)

    df["user_type"] = 2
    df.loc[bot_mask, "user_type"] = 1
    df.loc[anon_mask, "user_type"] = 0

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Update revisions parquet is_bot and user_type with temporary account handling."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input revisions parquet"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output updated revisions parquet"
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    print(f"Loading: {input_path}")
    df = pd.read_parquet(input_path)

    required_cols = ["user_id", "user_text", "is_bot"]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    print("Cleaning is_bot ...")
    df["is_bot"] = clean_is_bot(df["is_bot"])

    print("Recomputing user_type ...")
    df = recompute_user_type(df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)

    print(f"Saved updated parquet to: {output_path}")

    print("\nSanity checks")
    print("is_bot value counts:")
    print(df["is_bot"].value_counts(dropna=False))

    print("\nuser_type value counts:")
    print(df["user_type"].value_counts(dropna=False).sort_index())

    print("\nTemporary-account examples:")
    temp_examples = df.loc[
        detect_temp_account(df["user_text"]),
        ["user_id", "user_text", "is_bot", "user_type"]
    ].head(20)
    print(temp_examples)


if __name__ == "__main__":
    main()