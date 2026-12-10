#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build weekly adoption / production summary for Korean Wikipedia.

This script creates a one-row-per-week dataset summarizing:
- total non-bot revisions
- WikiVault non-bot revisions
- bytes added / removed
- new page creation
- active logged-in non-bot editors

Filtering:
- keeps only the requested namespace (default: 0)
- excludes redirect pages using page_attributes.parquet
- restricts rows to the requested date window using revision timestamp

Recommended usage:
python 3_dataset_creation/build_adoption_weekly_summary_remove_redirect.py \
    --revisions-path data/2_canonical/revisions.parquet \
    --page-attributes-path data/2_canonical/page_attributes.parquet \
    --output-path data/3_analysis/adoption/adoption_weekly_summary_redirect_removed.parquet \
    --start-date 2024-07-01 \
    --end-date 2026-03-01 \
    --namespace 0
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ============================================================
# Required input schema
# ============================================================

REQUIRED_REVISION_COLUMNS = [
    "page_id",
    "namespace",
    "rev_id",
    "parent_id",
    "timestamp",
    "user_id",
    "user_type",
    "user_text",
    "delta_bytes",
    "is_wikivault",
    "is_bot",
    "week",
    "week_offset",
]

REQUIRED_PAGE_COLUMNS = [
    "page_id",
    "page_is_redirect",
]


# ============================================================
# Argument parsing
# ============================================================

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build one-row-per-week adoption summary from revisions parquet."
    )
    ap.add_argument(
        "--revisions-path",
        required=True,
        help="Path to revisions parquet file.",
    )
    ap.add_argument(
        "--page-attributes-path",
        required=True,
        help="Path to page_attributes parquet file (used to exclude redirects).",
    )
    ap.add_argument(
        "--output-path",
        required=True,
        help="Path to output parquet file.",
    )
    ap.add_argument(
        "--start-date",
        required=True,
        help="Inclusive start date in YYYY-MM-DD.",
    )
    ap.add_argument(
        "--end-date",
        required=True,
        help="Inclusive end date in YYYY-MM-DD.",
    )
    ap.add_argument(
        "--namespace",
        type=int,
        default=0,
        help="Namespace to keep. Default: 0.",
    )
    return ap.parse_args()


# ============================================================
# Helpers
# ============================================================

def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def validate_required_columns(df: pd.DataFrame, required: Iterable[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {df_name}: {missing}")


def coerce_bool(series: pd.Series) -> pd.Series:
    """
    Robust coercion for boolean-ish columns.
    Handles bool, 0/1, 0.0/1.0, string variants like 'true', 'false', '1', '0'.
    Missing values become False.
    """
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)

    if pd.api.types.is_numeric_dtype(series):
        return series.fillna(0).astype(float).eq(1.0)

    s = series.astype("string").str.strip().str.lower()
    true_vals = {"true", "1", "1.0", "t", "yes", "y"}
    return s.isin(true_vals)


def clean_parent_id(series: pd.Series) -> pd.Series:
    """
    Standardize parent_id so that page-creation revisions are null.
    Handles NA/NULL/None/empty string.
    """
    s = series.astype("string").str.strip()
    null_like = s.isna() | s.isin(["", "NULL", "None", "nan", "<NA>"])
    out = s.copy()
    out[null_like] = pd.NA
    return out


def parse_mixed_timestamp(series: pd.Series) -> pd.Series:
    """
    Parse timestamps that may appear in mixed formats, e.g.
    - 2004-12-08 11:07:03
    - 2002-10-11 08:09:52+00:00
    - 2001-10-16T20:14:08Z
    """
    return pd.to_datetime(series, errors="coerce", utc=True)


def validate_week_mapping(df: pd.DataFrame) -> None:
    """
    Each week should map to exactly one week_offset.
    """
    check = df.groupby("week", dropna=False)["week_offset"].nunique(dropna=False)
    bad = check[check > 1]
    if not bad.empty:
        raise ValueError(
            "Found week values mapping to multiple week_offset values:\n"
            f"{bad.to_string()}"
        )


# ============================================================
# Core loading / filtering
# ============================================================

def load_non_redirect_page_ids(page_attributes_path: Path) -> pd.Index:
    pages = pd.read_parquet(page_attributes_path, columns=REQUIRED_PAGE_COLUMNS)
    validate_required_columns(pages, REQUIRED_PAGE_COLUMNS, "page_attributes")

    pages["page_is_redirect"] = coerce_bool(pages["page_is_redirect"])
    non_redirect_page_ids = pages.loc[~pages["page_is_redirect"], "page_id"].dropna().unique()

    print(f"[INFO] Non-redirect pages loaded: {len(non_redirect_page_ids):,}")
    return pd.Index(non_redirect_page_ids)


def load_and_filter_revisions(
    revisions_path: Path,
    non_redirect_page_ids: pd.Index,
    start_date: str,
    end_date: str,
    namespace: int,
) -> pd.DataFrame:
    df = pd.read_parquet(revisions_path)
    validate_required_columns(df, REQUIRED_REVISION_COLUMNS, "revisions")

    # Parse revision timestamp
    df["timestamp"] = parse_mixed_timestamp(df["timestamp"])
    if df["timestamp"].isna().any():
        n_bad = int(df["timestamp"].isna().sum())
        print(f"[WARN] Dropping {n_bad:,} rows with invalid revision timestamp.")
        df = df[df["timestamp"].notna()].copy()

    # Parse week
    df["week"] = parse_mixed_timestamp(df["week"]).dt.tz_localize(None)
    if df["week"].isna().any():
        n_bad = int(df["week"].isna().sum())
        print(f"[WARN] Dropping {n_bad:,} rows with invalid week.")
        df = df[df["week"].notna()].copy()

    # Inclusive end date -> next-day exclusive bound
    start_ts = pd.Timestamp(start_date, tz="UTC")
    end_ts_exclusive = pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=1)

    # Filter:
    # 1) requested namespace
    # 2) requested date range
    # 3) non-redirect pages only
    df = df[
        (df["namespace"] == namespace)
        & (df["timestamp"] >= start_ts)
        & (df["timestamp"] < end_ts_exclusive)
        & (df["page_id"].isin(non_redirect_page_ids))
    ].copy()

    print(f"[INFO] Rows after namespace/time/non-redirect filtering: {len(df):,}")
    return df


# ============================================================
# Revision-level preparation
# ============================================================

def prepare_revision_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standardize booleans
    df["is_wikivault"] = coerce_bool(df["is_wikivault"])
    df["is_bot"] = coerce_bool(df["is_bot"])

    # Standardize parent_id for creation revision detection
    df["parent_id"] = clean_parent_id(df["parent_id"])
    df["is_creation_revision"] = df["parent_id"].isna()

    # Numeric bytes
    df["delta_bytes"] = pd.to_numeric(df["delta_bytes"], errors="coerce").fillna(0)

    # Numeric user_type
    df["user_type"] = pd.to_numeric(df["user_type"], errors="coerce").astype("Int64")

    # Numeric user_id
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").astype("Int64")

    # Clean user_text
    df["user_text"] = df["user_text"].astype("string")

    # Byte helper columns
    df["positive_delta_bytes"] = df["delta_bytes"].clip(lower=0)
    df["negative_delta_bytes_abs"] = (-df["delta_bytes"].clip(upper=0))

    # Convenience masks
    df["is_nonbot"] = ~df["is_bot"]

    # 0 = anonymous
    # 1 = bot
    # 2 = logged_in_human
    df["is_logged_in_human"] = df["user_type"].eq(2)

    return df


# ============================================================
# Weekly aggregation
# ============================================================

def aggregate_weekly(df: pd.DataFrame) -> pd.DataFrame:
    validate_week_mapping(df)

    def _weekly_agg(g: pd.DataFrame) -> pd.Series:
        nonbot_mask = g["is_nonbot"]
        bot_mask = ~g["is_nonbot"]
        wv_mask = g["is_wikivault"]
        nonwv_mask = ~g["is_wikivault"]
        creation_mask = g["is_creation_revision"]
        logged_in_mask = g["is_logged_in_human"]

        return pd.Series(
            {
                "total_revisions": int(g.loc[nonbot_mask, "rev_id"].count()),
                "total_bot_revisions": int(g.loc[bot_mask, "rev_id"].count()),
                "total_revisions_including_bots": int(g["rev_id"].count()),

                "total_wv_revisions": int(
                    g.loc[nonbot_mask & wv_mask, "rev_id"].count()
                ),
                "total_nonwv_revisions": int(
                    g.loc[nonbot_mask & nonwv_mask, "rev_id"].count()
                ),

                "net_delta_bytes": float(g.loc[nonbot_mask, "delta_bytes"].sum()),
                "positive_delta_bytes": float(
                    g.loc[nonbot_mask, "positive_delta_bytes"].sum()
                ),
                "negative_delta_bytes": float(
                    g.loc[nonbot_mask, "negative_delta_bytes_abs"].sum()
                ),

                "wv_net_delta_bytes": float(
                    g.loc[nonbot_mask & wv_mask, "delta_bytes"].sum()
                ),
                "wv_positive_delta_bytes": float(
                    g.loc[nonbot_mask & wv_mask, "positive_delta_bytes"].sum()
                ),
                "wv_negative_delta_bytes": float(
                    g.loc[nonbot_mask & wv_mask, "negative_delta_bytes_abs"].sum()
                ),

                "nonwv_net_delta_bytes": float(
                    g.loc[nonbot_mask & nonwv_mask, "delta_bytes"].sum()
                ),
                "nonwv_positive_delta_bytes": float(
                    g.loc[nonbot_mask & nonwv_mask, "positive_delta_bytes"].sum()
                ),
                "nonwv_negative_delta_bytes": float(
                    g.loc[nonbot_mask & nonwv_mask, "negative_delta_bytes_abs"].sum()
                ),

                "total_new_pages": int(
                    g.loc[creation_mask & nonbot_mask, "page_id"].nunique(dropna=True)
                ),
                "total_wv_new_pages": int(
                    g.loc[creation_mask & nonbot_mask & wv_mask, "page_id"].nunique(dropna=True)
                ),
                "total_nonwv_new_pages": int(
                    g.loc[creation_mask & nonbot_mask & nonwv_mask, "page_id"].nunique(dropna=True)
                ),

                "total_new_page_creation_bytes": float(
                    g.loc[creation_mask & nonbot_mask, "delta_bytes"].sum()
                ),
                "wv_new_page_creation_bytes": float(
                    g.loc[creation_mask & nonbot_mask & wv_mask, "delta_bytes"].sum()
                ),
                "nonwv_new_page_creation_bytes": float(
                    g.loc[creation_mask & nonbot_mask & nonwv_mask, "delta_bytes"].sum()
                ),

                "active_editors": int(
                    g.loc[logged_in_mask, "user_id"].nunique(dropna=True)
                ),
                "active_editors_list": (
                    g.loc[logged_in_mask, "user_text"]
                    .dropna()
                    .drop_duplicates()
                    .tolist()
                ),
                "active_wv_editors": int(
                    g.loc[logged_in_mask & wv_mask, "user_id"].nunique(dropna=True)
                ),
                "active_nonwv_editors": int(
                    g.loc[logged_in_mask & nonwv_mask, "user_id"].nunique(dropna=True)
                ),
                "new_page_creators": int(
                    g.loc[creation_mask & logged_in_mask, "user_id"].nunique(dropna=True)
                ),
                "wv_new_page_creators": int(
                    g.loc[creation_mask & logged_in_mask & wv_mask, "user_id"].nunique(dropna=True)
                ),
            }
        )

    summary = (
        df.groupby(["week", "week_offset"], dropna=False)
        .apply(_weekly_agg)
        .reset_index()
        .sort_values(["week_offset", "week"])
        .reset_index(drop=True)
    )

    summary["is_post_deployment"] = summary["week_offset"] >= 0

    summary["share_wv_revisions"] = np.where(
        summary["total_revisions"] > 0,
        summary["total_wv_revisions"] / summary["total_revisions"],
        np.nan,
    )
    summary["share_wv_new_pages"] = np.where(
        summary["total_new_pages"] > 0,
        summary["total_wv_new_pages"] / summary["total_new_pages"],
        np.nan,
    )
    summary["share_wv_positive_delta_bytes"] = np.where(
        summary["positive_delta_bytes"] > 0,
        summary["wv_positive_delta_bytes"] / summary["positive_delta_bytes"],
        np.nan,
    )
    summary["share_active_wv_editors"] = np.where(
        summary["active_editors"] > 0,
        summary["active_wv_editors"] / summary["active_editors"],
        np.nan,
    )

    ordered_cols = [
        "week",
        "week_offset",
        "is_post_deployment",

        "total_revisions",
        "total_bot_revisions",
        "total_revisions_including_bots",
        "total_wv_revisions",
        "total_nonwv_revisions",

        "net_delta_bytes",
        "positive_delta_bytes",
        "negative_delta_bytes",
        "wv_net_delta_bytes",
        "wv_positive_delta_bytes",
        "wv_negative_delta_bytes",
        "nonwv_net_delta_bytes",
        "nonwv_positive_delta_bytes",
        "nonwv_negative_delta_bytes",

        "total_new_pages",
        "total_wv_new_pages",
        "total_nonwv_new_pages",
        "total_new_page_creation_bytes",
        "wv_new_page_creation_bytes",
        "nonwv_new_page_creation_bytes",

        "active_editors",
        "active_editors_list",
        "active_wv_editors",
        "active_nonwv_editors",
        "new_page_creators",
        "wv_new_page_creators",

        "share_wv_revisions",
        "share_wv_new_pages",
        "share_wv_positive_delta_bytes",
        "share_active_wv_editors",
    ]

    summary = summary.loc[:, ordered_cols]
    return summary


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    revisions_path = Path(args.revisions_path)
    page_attributes_path = Path(args.page_attributes_path)
    output_path = Path(args.output_path)

    print("[INFO] Loading non-redirect page IDs...")
    non_redirect_page_ids = load_non_redirect_page_ids(page_attributes_path)

    print("[INFO] Loading and filtering revisions...")
    df = load_and_filter_revisions(
        revisions_path=revisions_path,
        non_redirect_page_ids=non_redirect_page_ids,
        start_date=args.start_date,
        end_date=args.end_date,
        namespace=args.namespace,
    )

    if df.empty:
        raise ValueError(
            "No rows remain after filtering. Check date range / namespace / redirect removal."
        )

    print("[INFO] Preparing revision-level helper columns...")
    df = prepare_revision_columns(df)

    print("[INFO] Aggregating to weekly summary...")
    summary = aggregate_weekly(df)

    ensure_parent_dir(output_path)

    print(f"[INFO] Saving parquet to: {output_path}")
    summary.to_parquet(output_path, index=False)

    print("[INFO] Done.")
    print(f"[INFO] Output rows: {len(summary):,}")
    print(f"[INFO] Output columns: {list(summary.columns)}")


if __name__ == "__main__":
    main()