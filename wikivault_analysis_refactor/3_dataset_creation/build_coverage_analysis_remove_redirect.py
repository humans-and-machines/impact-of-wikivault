#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build coverage-analysis datasets for Korean Wikipedia / WikiVault.

This script creates two outputs:

1) page-level classification parquet
   Each page is labeled with coverage-related flags:
   - all_pages
   - en_older_interlinked_pages
   - wv_en_older_interlinked_pages
   - ko_first_or_no_en_pages

2) weekly coverage panel parquet
   For each week and coverage type, compute:
   - revisions: NON-BOT revisions only (creation revisions included)
   - added_bytes: sum of positive delta_bytes from NON-BOT revisions
   - created_pages: page-table-based page creations by page_created_timestamp week

Analysis universe:
- namespace 0 pages only
- redirect pages excluded
- revisions restricted to namespace 0, non-redirect pages only

Coverage type definitions:
- all_pages:
    all namespace-0, non-redirect pages

- en_older_interlinked_pages:
    page has English interlink
    AND en_page_creation_timestamp < ko page_created_timestamp

- wv_en_older_interlinked_pages:
    wv_edited == True
    AND page has English interlink
    AND en_page_creation_timestamp < ko page_created_timestamp

- ko_first_or_no_en_pages:
    no English interlink
    OR en_page_creation_timestamp is missing
    OR ko page_created_timestamp is missing
    OR en_page_creation_timestamp >= ko page_created_timestamp

Important:
- Page classification uses page_attributes.
- Weekly revisions / added_bytes use revisions table.
- Weekly created_pages use page_attributes table.
- Revisions and added_bytes are NON-BOT only.
- Revisions include creation revisions.
- Redirect pages are excluded from both outputs.

Expected timestamp examples:
- page_created_timestamp:      2002-10-11 08:09:52+00:00
- en_page_creation_timestamp:  2001-10-16T20:14:08Z
- revision timestamp:          2004-12-08 11:07:03

Example:
python 3_dataset_creation/build_coverage_analysis_remove_redirect.py \
    --page-attributes-path data/2_canonical/page_attributes.parquet \
    --revisions-path data/2_canonical/revisions.parquet \
    --page-output-path data/3_analysis/coverage/coverage_page_classification/coverage_page_classification.parquet \
    --weekly-output-path data/3_analysis/coverage/coverage_weekly_panel.parquet \
    --start-date 2024-07-01 \
    --end-date 2026-03-01
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def coerce_bool(series: pd.Series) -> pd.Series:
    """
    Coerce common bool-like values into pandas nullable boolean dtype.
    """
    if series is None:
        return pd.Series(dtype="boolean")

    if pd.api.types.is_bool_dtype(series):
        return series.astype("boolean")

    mapping = {
        True: True,
        False: False,
        1: True,
        0: False,
        1.0: True,
        0.0: False,
        "1": True,
        "0": False,
        "true": True,
        "false": False,
        "True": True,
        "False": False,
        "TRUE": True,
        "FALSE": False,
        "t": True,
        "f": False,
        "T": True,
        "F": False,
        "yes": True,
        "no": False,
        "Yes": True,
        "No": False,
        "Y": True,
        "N": False,
    }

    s = series.map(lambda x: mapping.get(x, pd.NA) if pd.notna(x) else pd.NA)
    return s.astype("boolean")


def parse_wiki_ts(series: pd.Series) -> pd.Series:
    """
    Parse mixed wiki timestamps into UTC-aware pandas datetimes.

    Handles examples like:
    - 20251201114700
    - 2002-10-11 08:09:52+00:00
    - 2001-10-16T20:14:08Z
    - 2004-12-08 11:07:03

    Returns:
        datetime64[ns, UTC]
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, errors="coerce", utc=True)

    s = series.copy()

    parsed_14 = pd.to_datetime(s, format="%Y%m%d%H%M%S", errors="coerce", utc=True)

    remaining = parsed_14.isna() & s.notna()
    if remaining.any():
        parsed_generic = pd.to_datetime(s[remaining], errors="coerce", utc=True)
        parsed_14.loc[remaining] = parsed_generic

    return parsed_14


def ensure_week_start(series: pd.Series) -> pd.Series:
    """
    Convert datetime-like timestamps to Monday week-start timestamps.
    Preserves UTC timezone awareness.
    """
    s = pd.to_datetime(series, errors="coerce", utc=True)
    return (s - pd.to_timedelta(s.dt.weekday, unit="D")).dt.normalize()


def build_page_classification(page_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build page-level coverage classification.

    Required columns:
    - page_id
    - page_namespace
    - page_title
    - page_created_timestamp
    - en_page_creation_timestamp
    - interlink_type
    - wv_edited
    - page_is_redirect
    """
    df = page_df.copy()

    df["ko_created_dt"] = parse_wiki_ts(df["page_created_timestamp"])
    df["en_created_dt"] = parse_wiki_ts(df["en_page_creation_timestamp"])
    df["wv_edited_bool"] = coerce_bool(df["wv_edited"]).fillna(False)

    # interlink_type
    # 0 = none
    # 1 = en_only
    # 2 = non_en_only
    # 3 = en_and_non_en
    interlink_type = pd.to_numeric(df["interlink_type"], errors="coerce")
    has_en_interlink = interlink_type.isin([1, 3])

    en_older_than_ko = (
        df["en_created_dt"].notna()
        & df["ko_created_dt"].notna()
        & (df["en_created_dt"] < df["ko_created_dt"])
    )

    ko_first_or_no_en = (
        (~has_en_interlink)
        | df["en_created_dt"].isna()
        | df["ko_created_dt"].isna()
        | (df["en_created_dt"] >= df["ko_created_dt"])
    )

    df["has_en_interlink"] = has_en_interlink.astype("boolean")
    df["en_older_than_ko"] = en_older_than_ko.astype("boolean")

    df["is_all_pages"] = True
    df["is_en_older_interlinked_pages"] = (has_en_interlink & en_older_than_ko).astype("boolean")
    df["is_wv_en_older_interlinked_pages"] = (
        df["wv_edited_bool"] & has_en_interlink & en_older_than_ko
    ).astype("boolean")
    df["is_ko_first_or_no_en_pages"] = ko_first_or_no_en.astype("boolean")

    df["coverage_primary_type"] = np.select(
        [
            df["is_wv_en_older_interlinked_pages"].fillna(False),
            df["is_en_older_interlinked_pages"].fillna(False),
            df["is_ko_first_or_no_en_pages"].fillna(False),
        ],
        [
            "wv_en_older_interlinked_pages",
            "en_older_interlinked_pages",
            "ko_first_or_no_en_pages",
        ],
        default="unclassified",
    )

    keep_cols = [
        "page_id",
        "page_namespace",
        "page_title",
        "page_is_redirect",
        "page_created_timestamp",
        "en_page_creation_timestamp",
        "ko_created_dt",
        "en_created_dt",
        "interlink_type",
        "wv_edited",
        "wv_edited_bool",
        "has_en_interlink",
        "en_older_than_ko",
        "is_all_pages",
        "is_en_older_interlinked_pages",
        "is_wv_en_older_interlinked_pages",
        "is_ko_first_or_no_en_pages",
        "coverage_primary_type",
    ]
    keep_cols = [c for c in keep_cols if c in df.columns]

    return df[keep_cols].copy()


def prepare_revisions(
    rev_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Prepare revision table for NON-BOT coverage analysis.

    Steps:
    - parse timestamp
    - derive / clean week
    - filter to [start_date, end_date)
    - keep NON-BOT revisions only
    - compute added_bytes = max(delta_bytes, 0)

    Required columns:
    - timestamp
    - is_bot
    - page_id
    """
    df = rev_df.copy()

    required_cols = ["timestamp", "is_bot", "page_id"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required revision columns: {missing}")

    df["timestamp_dt"] = parse_wiki_ts(df["timestamp"])

    if "week" in df.columns:
        df["week_dt"] = pd.to_datetime(df["week"], errors="coerce", utc=True)
        missing_week = df["week_dt"].isna()
        if missing_week.any():
            df.loc[missing_week, "week_dt"] = ensure_week_start(df.loc[missing_week, "timestamp_dt"])
    else:
        df["week_dt"] = ensure_week_start(df["timestamp_dt"])

    start_dt = pd.Timestamp(start_date, tz="UTC")
    end_dt = pd.Timestamp(end_date, tz="UTC")
    df = df[(df["timestamp_dt"] >= start_dt) & (df["timestamp_dt"] < end_dt)].copy()

    is_bot = coerce_bool(df["is_bot"]).fillna(False)
    df = df[~is_bot].copy()

    if "delta_bytes" in df.columns:
        delta = pd.to_numeric(df["delta_bytes"], errors="coerce").fillna(0)
    else:
        parent_bytes = pd.to_numeric(df.get("parent_bytes"), errors="coerce").fillna(0)
        current_bytes = pd.to_numeric(df.get("bytes"), errors="coerce").fillna(0)
        delta = current_bytes - parent_bytes

    df["delta_bytes_clean"] = delta
    df["added_bytes"] = np.where(df["delta_bytes_clean"] > 0, df["delta_bytes_clean"], 0)

    return df


def make_week_grid(start_date: str, end_date: str) -> pd.DataFrame:
    """
    Build a Monday-aligned weekly grid in UTC.
    Includes all week starts < end_date.
    """
    start_dt = pd.Timestamp(start_date, tz="UTC")
    end_dt = pd.Timestamp(end_date, tz="UTC")

    first_monday = start_dt - pd.Timedelta(days=start_dt.weekday())
    weeks = pd.date_range(start=first_monday, end=end_dt, freq="W-MON", tz="UTC")
    weeks = weeks[weeks < end_dt]

    return pd.DataFrame({"week": weeks})


def build_weekly_panel(
    page_class_df: pd.DataFrame,
    rev_df: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    """
    Build weekly metrics by coverage type.

    Metrics:
    - revisions: count of NON-BOT revisions (creation revisions included)
    - added_bytes: sum of positive delta_bytes from NON-BOT revisions
    - created_pages: page-table-based page creations by ko page_created_timestamp week
    """
    type_specs = {
        "all_pages": "is_all_pages",
        "en_older_interlinked_pages": "is_en_older_interlinked_pages",
        "wv_en_older_interlinked_pages": "is_wv_en_older_interlinked_pages",
        "ko_first_or_no_en_pages": "is_ko_first_or_no_en_pages",
    }

    weeks_df = make_week_grid(start_date=start_date, end_date=end_date)
    page_df = page_class_df.copy()
    page_df["ko_created_week"] = ensure_week_start(page_df["ko_created_dt"])

    start_dt = pd.Timestamp(start_date, tz="UTC")
    end_dt = pd.Timestamp(end_date, tz="UTC")

    results = []

    for coverage_type, flag_col in type_specs.items():
        flagged_pages = page_df[page_df[flag_col].fillna(False)].copy()
        flagged_page_ids = set(flagged_pages["page_id"].dropna().astype("int64").tolist())

        flagged_revs = rev_df[rev_df["page_id"].isin(flagged_page_ids)].copy()

        if "rev_id" in flagged_revs.columns:
            weekly_revs = (
                flagged_revs.groupby("week_dt", dropna=False)
                .agg(
                    revisions=("rev_id", "count"),
                    added_bytes=("added_bytes", "sum"),
                )
                .reset_index()
                .rename(columns={"week_dt": "week"})
            )
        else:
            weekly_revs = (
                flagged_revs.groupby("week_dt", dropna=False)
                .agg(
                    revisions=("page_id", "size"),
                    added_bytes=("added_bytes", "sum"),
                )
                .reset_index()
                .rename(columns={"week_dt": "week"})
            )

        weekly_created = (
            flagged_pages[
                (flagged_pages["ko_created_dt"] >= start_dt)
                & (flagged_pages["ko_created_dt"] < end_dt)
            ]
            .groupby("ko_created_week", dropna=False)
            .agg(created_pages=("page_id", "nunique"))
            .reset_index()
            .rename(columns={"ko_created_week": "week"})
        )

        merged = weeks_df.merge(weekly_revs, on="week", how="left")
        merged = merged.merge(weekly_created, on="week", how="left")

        merged["coverage_type"] = coverage_type
        merged["revisions"] = merged["revisions"].fillna(0).astype("int64")
        merged["added_bytes"] = merged["added_bytes"].fillna(0).astype("int64")
        merged["created_pages"] = merged["created_pages"].fillna(0).astype("int64")

        results.append(merged)

    out = pd.concat(results, ignore_index=True)
    out = out[
        ["week", "coverage_type", "revisions", "added_bytes", "created_pages"]
    ].sort_values(["coverage_type", "week"]).reset_index(drop=True)

    return out


def validate_outputs(
    page_class_df: pd.DataFrame,
    rev_df_filtered: pd.DataFrame,
    rev_prepped: pd.DataFrame,
    weekly_df: pd.DataFrame,
) -> None:
    """
    Print compact validation summaries.
    """
    print("\n[Validation] Filtered page universe")
    print(f"  - ns0_nonredirect_pages: {len(page_class_df):,}")
    print(f"  - ns0_nonredirect_unique_page_ids: {page_class_df['page_id'].nunique():,}")

    print("\n[Validation] Page classification counts")
    for col in [
        "is_all_pages",
        "is_en_older_interlinked_pages",
        "is_wv_en_older_interlinked_pages",
        "is_ko_first_or_no_en_pages",
    ]:
        if col in page_class_df.columns:
            count = int(page_class_df[col].fillna(False).sum())
            print(f"  - {col}: {count:,}")

    print("\n[Validation] Filtered revision universe")
    print(f"  - ns0_nonredirect_revisions_raw: {len(rev_df_filtered):,}")

    print("\n[Validation] Non-bot revision totals")
    print(f"  - prepared_nonbot_revisions: {len(rev_prepped):,}")
    print(f"  - prepared_nonbot_added_bytes: {int(rev_prepped['added_bytes'].sum()):,}")

    print("\n[Validation] Weekly totals by coverage_type")
    summary = (
        weekly_df.groupby("coverage_type", dropna=False)
        .agg(
            weeks=("week", "nunique"),
            revisions=("revisions", "sum"),
            added_bytes=("added_bytes", "sum"),
            created_pages=("created_pages", "sum"),
        )
        .reset_index()
    )
    print(summary.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--page-attributes-path",
        required=True,
        help="Path to page_attributes.parquet",
    )
    ap.add_argument(
        "--revisions-path",
        required=True,
        help="Path to revisions_full.parquet",
    )
    ap.add_argument(
        "--page-output-path",
        required=True,
        help="Output parquet path for page-level classification",
    )
    ap.add_argument(
        "--weekly-output-path",
        required=True,
        help="Output parquet path for weekly panel",
    )
    ap.add_argument(
        "--start-date",
        default="2024-07-01",
        help="Inclusive start date (YYYY-MM-DD)",
    )
    ap.add_argument(
        "--end-date",
        default="2026-03-01",
        help="Exclusive end date (YYYY-MM-DD)",
    )
    args = ap.parse_args()

    page_path = Path(args.page_attributes_path)
    revisions_path = Path(args.revisions_path)
    page_output_path = Path(args.page_output_path)
    weekly_output_path = Path(args.weekly_output_path)

    page_output_path.parent.mkdir(parents=True, exist_ok=True)
    weekly_output_path.parent.mkdir(parents=True, exist_ok=True)

    print("[1/6] Reading page attributes...")
    page_df = pd.read_parquet(page_path)

    print("[2/6] Reading revisions...")
    rev_df = pd.read_parquet(revisions_path)

    # Validate required structural columns for filtering
    if "page_namespace" not in page_df.columns:
        raise ValueError("page_attributes parquet must contain 'page_namespace'")
    if "page_is_redirect" not in page_df.columns:
        raise ValueError("page_attributes parquet must contain 'page_is_redirect'")
    if "page_id" not in page_df.columns:
        raise ValueError("page_attributes parquet must contain 'page_id'")
    if "namespace" not in rev_df.columns:
        raise ValueError("revisions parquet must contain 'namespace'")
    if "page_id" not in rev_df.columns:
        raise ValueError("revisions parquet must contain 'page_id'")

    print("[3/6] Filtering to namespace 0, non-redirect pages...")
    page_namespace = pd.to_numeric(page_df["page_namespace"], errors="coerce")
    page_is_redirect = coerce_bool(page_df["page_is_redirect"]).fillna(False)

    page_df = page_df[
        (page_namespace == 0) &
        (~page_is_redirect)
    ].copy()

    valid_page_ids = set(page_df["page_id"].dropna().astype("int64").tolist())

    rev_namespace = pd.to_numeric(rev_df["namespace"], errors="coerce")
    rev_df = rev_df[rev_namespace == 0].copy()
    rev_df = rev_df[rev_df["page_id"].isin(valid_page_ids)].copy()

    required_page_cols = [
        "page_id",
        "page_created_timestamp",
        "en_page_creation_timestamp",
        "interlink_type",
        "wv_edited",
    ]
    missing_page_cols = [c for c in required_page_cols if c not in page_df.columns]
    if missing_page_cols:
        raise ValueError(f"Missing required page columns: {missing_page_cols}")

    print("[4/6] Building page-level classification...")
    page_class_df = build_page_classification(page_df)

    print("[5/6] Preparing non-bot revisions and building weekly panel...")
    rev_prepped = prepare_revisions(
        rev_df=rev_df,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    weekly_df = build_weekly_panel(
        page_class_df=page_class_df,
        rev_df=rev_prepped,
        start_date=args.start_date,
        end_date=args.end_date,
    )

    print("[6/6] Writing outputs...")
    page_class_df.to_parquet(page_output_path, index=False)
    weekly_df.to_parquet(weekly_output_path, index=False)

    validate_outputs(
        page_class_df=page_class_df,
        rev_df_filtered=rev_df,
        rev_prepped=rev_prepped,
        weekly_df=weekly_df,
    )

    print("\nDone.")
    print(f"Page-level output:  {page_output_path}")
    print(f"Weekly panel output: {weekly_output_path}")


if __name__ == "__main__":
    main()