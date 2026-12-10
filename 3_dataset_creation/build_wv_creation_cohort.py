#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build page-level creation cohort for WikiVault downstream labor analysis.

This script creates one row per page and labels each page into one of:
- wv_created
- non_wv_created_but_wv_edited
- pure_non_wv

Key design:
- Use page_attributes.wv_edited as the canonical page-level "ever_wv_edited" flag
- Use revisions only to identify:
    1) the first observable creation revision
    2) whether a WV edit happened after creation

Recommended usage:
python src/dataset_builders/build_wv_creation_cohort.py \
    --revisions-path data/canonical/revisions/revisions_full.parquet \
    --page-attributes-path data/canonical/page_attributes/page_attributes.parquet \
    --output-path data/analysis/labor/wv_creation_cohort.parquet \
    --namespace 0 \
    --exclude-redirects
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


REQUIRED_REVISION_COLUMNS = [
    "page_id",
    "page_title",
    "rev_id",
    "parent_id",
    "timestamp",
    "user_id",
    "user_text",
    "text_len",
    "is_wikivault",
    "is_bot",
]

REQUIRED_PAGE_COLUMNS = [
    "page_id",
    "page_namespace",
    "page_title",
    "page_is_redirect",
    "page_created_timestamp",
    "page_len",
    "page_latest",
    "wv_edited",
    "initial_wv_edit_timestamp",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build page-level WikiVault creation cohort."
    )
    parser.add_argument(
        "--revisions-path",
        type=Path,
        required=True,
        help="Path to revisions parquet.",
    )
    parser.add_argument(
        "--page-attributes-path",
        type=Path,
        required=True,
        help="Path to page_attributes parquet.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Where to save output cohort parquet.",
    )
    parser.add_argument(
        "--namespace",
        type=int,
        default=0,
        help="Namespace to include. Default: 0",
    )
    parser.add_argument(
        "--exclude-redirects",
        action="store_true",
        help="Exclude redirect pages.",
    )
    return parser.parse_args()


def validate_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} missing required columns: {missing}")


def ensure_datetime(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df


def load_inputs(
    revisions_path: Path,
    page_attributes_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    revisions = pd.read_parquet(revisions_path)
    pages = pd.read_parquet(page_attributes_path)

    validate_columns(revisions, REQUIRED_REVISION_COLUMNS, "revisions")
    validate_columns(pages, REQUIRED_PAGE_COLUMNS, "page_attributes")

    revisions = ensure_datetime(revisions, ["timestamp"])
    pages = ensure_datetime(
        pages,
        ["page_created_timestamp", "initial_wv_edit_timestamp"],
    )

    return revisions, pages


def filter_pages(
    pages: pd.DataFrame,
    namespace: int,
    exclude_redirects: bool,
) -> pd.DataFrame:
    out = pages.loc[pages["page_namespace"] == namespace].copy()

    if exclude_redirects:
        out = out.loc[out["page_is_redirect"] == 0].copy()

    return out


def build_first_revision_table(revisions: pd.DataFrame) -> pd.DataFrame:
    """
    One row per page: the earliest observable revision in the dump.
    Sort by timestamp, then rev_id for deterministic tie-breaking.
    """
    rev = revisions.copy()

    rev = rev.sort_values(
        by=["page_id", "timestamp", "rev_id"],
        ascending=[True, True, True],
        kind="mergesort",
    )

    first_rev = rev.groupby("page_id", as_index=False).first()

    first_rev = first_rev.rename(
        columns={
            "rev_id": "creation_rev_id",
            "timestamp": "creation_revision_timestamp",
            "user_id": "creator_user_id",
            "user_text": "creator_user_text",
            "text_len": "creation_text_len",
            "is_wikivault": "creation_is_wikivault",
            "is_bot": "creator_is_bot",
        }
    )

    keep_cols = [
        "page_id",
        "page_title",
        "creation_rev_id",
        "parent_id",
        "creation_revision_timestamp",
        "creator_user_id",
        "creator_user_text",
        "creation_text_len",
        "creation_is_wikivault",
        "creator_is_bot",
    ]
    return first_rev[keep_cols].copy()


def build_page_level_revision_counts(revisions: pd.DataFrame) -> pd.DataFrame:
    """
    Page-level revision counts from revisions.
    """
    rev = revisions.copy()

    counts = (
        rev.groupby("page_id", as_index=False)
        .agg(
            total_revisions=("rev_id", "count"),
            total_nonbot_revisions=("is_bot", lambda x: int((x == 0).sum())),
            total_wv_revisions=("is_wikivault", "sum"),
        )
    )

    return counts


def build_first_wv_after_creation(
    revisions: pd.DataFrame,
    first_rev: pd.DataFrame,
) -> pd.DataFrame:
    """
    For each page, find whether there is a WV edit AFTER the creation revision,
    and when the first such WV edit happened.
    """
    rev = revisions.copy()

    first_rev_small = first_rev[
        ["page_id", "creation_rev_id", "creation_revision_timestamp"]
    ].copy()

    rev = rev.merge(first_rev_small, on="page_id", how="inner")

    later_wv = rev.loc[
        (rev["is_wikivault"] == 1)
        & (
            (rev["timestamp"] > rev["creation_revision_timestamp"])
            | (
                (rev["timestamp"] == rev["creation_revision_timestamp"])
                & (rev["rev_id"] != rev["creation_rev_id"])
            )
        )
    ].copy()

    if later_wv.empty:
        return pd.DataFrame(
            columns=[
                "page_id",
                "ever_wv_after_creation",
                "first_wv_after_creation_timestamp",
            ]
        )

    later_wv = later_wv.sort_values(
        by=["page_id", "timestamp", "rev_id"],
        ascending=[True, True, True],
        kind="mergesort",
    )

    first_later_wv = later_wv.groupby("page_id", as_index=False).first()
    first_later_wv["ever_wv_after_creation"] = 1
    first_later_wv = first_later_wv.rename(
        columns={"timestamp": "first_wv_after_creation_timestamp"}
    )

    return first_later_wv[
        ["page_id", "ever_wv_after_creation", "first_wv_after_creation_timestamp"]
    ].copy()


def assign_cohort_type(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["creation_is_wikivault"] = out["creation_is_wikivault"].fillna(0).astype(int)
    out["ever_wv_edited"] = out["ever_wv_edited"].fillna(0).astype(int)
    out["ever_wv_after_creation"] = out["ever_wv_after_creation"].fillna(0).astype(int)

    conditions = [
        out["creation_is_wikivault"] == 1,
        (out["creation_is_wikivault"] == 0) & (out["ever_wv_after_creation"] == 1),
        (out["creation_is_wikivault"] == 0) & (out["ever_wv_edited"] == 0),
    ]
    choices = [
        "wv_created",
        "non_wv_created_but_wv_edited",
        "pure_non_wv",
    ]

    out["cohort_type"] = np.select(conditions, choices, default="other")

    out["is_wv_created"] = (out["cohort_type"] == "wv_created").astype(int)
    out["is_non_wv_created_but_wv_edited"] = (
        out["cohort_type"] == "non_wv_created_but_wv_edited"
    ).astype(int)
    out["is_pure_non_wv"] = (out["cohort_type"] == "pure_non_wv").astype(int)

    return out


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["creation_month"] = out["page_created_timestamp"].dt.to_period("M").astype(str)
    out["creation_date"] = out["page_created_timestamp"].dt.date.astype(str)

    return out


def main() -> None:
    args = parse_args()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)

    revisions, pages = load_inputs(
        revisions_path=args.revisions_path,
        page_attributes_path=args.page_attributes_path,
    )

    pages = filter_pages(
        pages=pages,
        namespace=args.namespace,
        exclude_redirects=args.exclude_redirects,
    )

    keep_page_ids = set(pages["page_id"].unique())
    revisions = revisions.loc[revisions["page_id"].isin(keep_page_ids)].copy()

    first_rev = build_first_revision_table(revisions)
    revision_counts = build_page_level_revision_counts(revisions)
    later_wv = build_first_wv_after_creation(revisions, first_rev)

    cohort = pages.merge(first_rev, on=["page_id", "page_title"], how="left")
    cohort = cohort.merge(revision_counts, on="page_id", how="left")
    cohort = cohort.merge(later_wv, on="page_id", how="left")

    # Use canonical page-level WV flag from page_attributes
    cohort["ever_wv_edited"] = cohort["wv_edited"].fillna(0).astype(int)

    cohort = assign_cohort_type(cohort)
    cohort = add_time_features(cohort)

    cohort["ever_wv_after_creation"] = cohort["ever_wv_after_creation"].fillna(0).astype(int)
    cohort["total_revisions"] = cohort["total_revisions"].fillna(0).astype(int)
    cohort["total_nonbot_revisions"] = cohort["total_nonbot_revisions"].fillna(0).astype(int)
    cohort["total_wv_revisions"] = cohort["total_wv_revisions"].fillna(0).astype(int)

    output_columns = [
        "page_id",
        "page_title",
        "page_namespace",
        "page_is_redirect",
        "page_created_timestamp",
        "creation_date",
        "creation_month",
        "creation_rev_id",
        "creation_revision_timestamp",
        "creator_user_id",
        "creator_user_text",
        "creator_is_bot",
        "creation_text_len",
        "page_len",
        "page_latest",
        "creation_is_wikivault",
        "ever_wv_edited",
        "ever_wv_after_creation",
        "first_wv_after_creation_timestamp",
        "total_revisions",
        "total_nonbot_revisions",
        "total_wv_revisions",
        "wv_edited",
        "initial_wv_edit_timestamp",
        "cohort_type",
        "is_wv_created",
        "is_non_wv_created_but_wv_edited",
        "is_pure_non_wv",
    ]

    cohort = cohort[output_columns].copy()

    cohort.to_parquet(args.output_path, index=False)

    print("=== Cohort build complete ===")
    print(f"Output: {args.output_path}")
    print(f"Rows: {len(cohort):,}")

    print("\nCohort type counts:")
    print(cohort["cohort_type"].value_counts(dropna=False).to_string())

    print("\nCohort type shares (%):")
    print(
        (cohort["cohort_type"].value_counts(normalize=True, dropna=False) * 100)
        .round(2)
        .to_string()
    )

    print("\nSanity check: pages with ever_wv_after_creation == 1 but ever_wv_edited == 0")
    bad_rows = (
        (cohort["ever_wv_after_creation"] == 1)
        & (cohort["ever_wv_edited"] == 0)
    ).sum()
    print(int(bad_rows))

    print("\nCreation timestamp mismatch summary (creation_revision_timestamp - page_created_timestamp):")
    diff = cohort["creation_revision_timestamp"] - cohort["page_created_timestamp"]
    print(diff.describe())


if __name__ == "__main__":
    main()