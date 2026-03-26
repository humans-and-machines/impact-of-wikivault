#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build reader-impact datasets from page_attributes + pageviews.

This script creates:

1) Page-level analysis dataset
   - one row per page
   - includes:
       * creation-anchored readership metrics
       * first-WikiVault-anchored readership metrics
       * generic event-time variables

2) Event-study daily panel (optional)
   - one row per page-day within a relative-day window around the event
   - event := first WikiVault edit if page has WV edit, else page creation
   - useful for daily event-study plots

Main use cases supported
------------------------
A. "What percentage of views go towards WikiVault-created pages?"
   -> use page-level dataset
   -> filter/aggregate by created_month and wv_at_creation
   -> use views_from_creation_3mo

B. "For pages created in month N, how many views do they get in the next 3 months?"
   -> use page-level dataset
   -> aggregate by created_month and wv_at_creation
   -> use views_from_creation_3mo, avg_daily_views_from_creation_3mo

C. "For pages with WV edits, how does readership look after first WV edit?"
   -> use page-level dataset
   -> use first_wv_* metrics
   -> or use daily panel for event study

Definitions
-----------
- has_wv_edit:
    page has a non-null initial_wv_edit_timestamp

- wv_at_creation:
    first WV edit timestamp == page creation timestamp
    (strict timestamp equality)

- event_time:
    first_wv_edit_timestamp if has_wv_edit else page_created_timestamp

- creation-anchored 3-month window:
    [page_created_date, page_created_date + 3 calendar months)

- first-WV-anchored 3-month window:
    [first_wv_edit_date, first_wv_edit_date + 3 calendar months)

- event-study panel:
    relative days in [--event-study-pre-days, --event-study-post-days]

Recommended usage
-----------------
python src/dataset_builders/build_pageview_reader_impact_dataset.py \
    --page-attributes-path data/canonical/page_attributes/page_attributes.parquet \
    --pageviews-path data/canonical/pageviews/pageviews.parquet \
    --output-page-level-path data/analysis/pageviews/pageview_reader_impact_pagelevel.parquet \
    --output-daily-panel-path data/analysis/pageviews/pageview_event_daily_panel.parquet \
    --namespace 0 \
    --event-study-pre-days 30 \
    --event-study-post-days 90
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# ============================================================
# Required schemas
# ============================================================

REQUIRED_PAGE_COLUMNS = [
    "page_id",
    "page_namespace",
    "page_is_redirect",
    "page_created_timestamp",
    "initial_wv_edit_timestamp",
    "wv_edited",
]

REQUIRED_PAGEVIEW_COLUMNS = [
    "page_id",
    "day",
    "views_total",
]


# ============================================================
# Helpers
# ============================================================

def validate_columns(df: pd.DataFrame, required: Iterable[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} missing required columns: {missing}")


def coerce_datetime_utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def coerce_bool_like(s: pd.Series) -> pd.Series:
    """
    Robust coercion for columns that may contain:
    - bool
    - 0/1
    - 0.0/1.0
    - "0"/"1"
    - "true"/"false"
    - NaN
    """
    if pd.api.types.is_bool_dtype(s):
        return s.fillna(False)

    if pd.api.types.is_numeric_dtype(s):
        return s.fillna(0).astype("Int64").fillna(0).astype(int).astype(bool)

    lowered = s.astype(str).str.strip().str.lower()
    true_vals = {"1", "true", "t", "yes", "y"}
    return lowered.isin(true_vals)


def ensure_directory(path_str: str) -> None:
    Path(path_str).parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# Load and prepare canonical inputs
# ============================================================

def load_pages(page_attributes_path: str, namespace: int) -> pd.DataFrame:
    pages = pd.read_parquet(page_attributes_path)
    validate_columns(pages, REQUIRED_PAGE_COLUMNS, "page_attributes")

    pages = pages.copy()

    pages["page_created_timestamp"] = coerce_datetime_utc(pages["page_created_timestamp"])
    pages["initial_wv_edit_timestamp"] = coerce_datetime_utc(pages["initial_wv_edit_timestamp"])
    pages["page_is_redirect"] = coerce_bool_like(pages["page_is_redirect"])
    pages["wv_edited"] = coerce_bool_like(pages["wv_edited"])

    # Restrict to canonical namespace and exclude redirects
    pages = pages.loc[
        (pages["page_namespace"] == namespace)
        & (~pages["page_is_redirect"])
    ].copy()

    # Drop rows without a valid creation timestamp, because creation-anchored analysis requires it
    pages = pages.loc[pages["page_created_timestamp"].notna()].copy()

    # WV status: trust timestamp first, then fall back to wv_edited
    pages["has_wv_edit"] = (
        pages["initial_wv_edit_timestamp"].notna() | pages["wv_edited"]
    )

    # If wv_edited=True but initial_wv_edit_timestamp is missing, we keep has_wv_edit=True
    # but first-WV anchored metrics cannot be computed. To avoid ambiguity in event_time,
    # we define event_time as first WV timestamp when available, else page creation.
    pages["wv_timestamp_available"] = pages["initial_wv_edit_timestamp"].notna()

    # Normalize to daily date because pageviews are daily aggregates
    pages["page_created_date"] = pages["page_created_timestamp"].dt.normalize()
    pages["created_month"] = (
        pages["page_created_timestamp"].dt.to_period("M").dt.to_timestamp().dt.tz_localize("UTC")
    )

    pages["first_wv_edit_date"] = pages["initial_wv_edit_timestamp"].dt.normalize()
    pages["first_wv_month"] = (
        pages["initial_wv_edit_timestamp"]
        .dt.to_period("M")
        .dt.to_timestamp()
        .dt.tz_localize("UTC")
    )

    # Strict definition: WV used on the creation edit itself
    pages["wv_at_creation"] = (
        pages["initial_wv_edit_timestamp"].notna()
        & (pages["initial_wv_edit_timestamp"] == pages["page_created_timestamp"])
    )

    pages["wv_after_creation"] = (
        pages["initial_wv_edit_timestamp"].notna()
        & (pages["initial_wv_edit_timestamp"] > pages["page_created_timestamp"])
    )

    pages["days_until_first_wv_edit"] = (
        (pages["first_wv_edit_date"] - pages["page_created_date"]).dt.days
    )

    # Generic event-time anchor:
    # - first WV edit if available
    # - else page creation
    pages["event_time"] = pages["initial_wv_edit_timestamp"].fillna(
        pages["page_created_timestamp"]
    )
    pages["event_date"] = pages["event_time"].dt.normalize()
    pages["event_month"] = (
        pages["event_time"].dt.to_period("M").dt.to_timestamp().dt.tz_localize("UTC")
    )

    pages["page_age_at_event_days"] = (
        (pages["event_date"] - pages["page_created_date"]).dt.days
    )

    pages["event_type"] = np.select(
        [
            pages["wv_at_creation"],
            pages["wv_after_creation"],
            ~pages["has_wv_edit"],
        ],
        [
            "wv_creation",
            "wv_existing_page",
            "non_wv_creation",
        ],
        default="wv_unknown_timing",
    )

    # Precompute window endpoints for efficient filtering after merge
    pages["created_date_plus_3mo"] = pages["page_created_date"] + pd.DateOffset(months=3)
    pages["first_wv_date_plus_3mo"] = pages["first_wv_edit_date"] + pd.DateOffset(months=3)
    pages["event_date_plus_3mo"] = pages["event_date"] + pd.DateOffset(months=3)

    keep_cols = [
        "page_id",
        "page_created_timestamp",
        "page_created_date",
        "created_month",
        "initial_wv_edit_timestamp",
        "first_wv_edit_date",
        "first_wv_month",
        "has_wv_edit",
        "wv_timestamp_available",
        "wv_at_creation",
        "wv_after_creation",
        "days_until_first_wv_edit",
        "event_time",
        "event_date",
        "event_month",
        "page_age_at_event_days",
        "event_type",
        "created_date_plus_3mo",
        "first_wv_date_plus_3mo",
        "event_date_plus_3mo",
    ]

    pages = pages[keep_cols].drop_duplicates(subset=["page_id"]).copy()
    return pages


def load_pageviews(pageviews_path: str) -> pd.DataFrame:
    pv = pd.read_parquet(pageviews_path)
    validate_columns(pv, REQUIRED_PAGEVIEW_COLUMNS, "views")

    pv = pv.copy()
    pv["day"] = coerce_datetime_utc(pv["day"]).dt.normalize()
    pv["views_total"] = pd.to_numeric(pv["views_total"], errors="coerce").fillna(0)

    pv = pv.loc[pv["day"].notna() & pv["page_id"].notna()].copy()

    # Defensive aggregation in case there are duplicate page_id-date rows
    pv = (
        pv.groupby(["page_id", "day"], as_index=False)
        .agg(views_total=("views_total", "sum"))
    )

    return pv


# ============================================================
# Build merged pageview-event frame
# ============================================================

def build_pageview_event_frame(pages: pd.DataFrame, pv: pd.DataFrame) -> pd.DataFrame:
    merged = pv.merge(
        pages,
        on="page_id",
        how="inner",
        validate="many_to_one",
    )

    merged["rel_day_creation"] = (
        merged["day"] - merged["page_created_date"]
    ).dt.days

    merged["rel_day_event"] = (
        merged["day"] - merged["event_date"]
    ).dt.days

    # first WV relative day is meaningful only where timestamp exists
    merged["rel_day_first_wv"] = (
        merged["day"] - merged["first_wv_edit_date"]
    ).dt.days

    # Calendar 3-month windows
    merged["in_creation_3mo"] = (
        (merged["day"] >= merged["page_created_date"])
        & (merged["day"] < merged["created_date_plus_3mo"])
    )

    merged["in_first_wv_3mo"] = (
        merged["first_wv_edit_date"].notna()
        & (merged["day"] >= merged["first_wv_edit_date"])
        & (merged["day"] < merged["first_wv_date_plus_3mo"])
    )

    merged["in_event_3mo"] = (
        (merged["day"] >= merged["event_date"])
        & (merged["day"] < merged["event_date_plus_3mo"])
    )

    return merged


# ============================================================
# Aggregate page-level metrics
# ============================================================

def aggregate_views_for_mask(
    df: pd.DataFrame,
    mask: pd.Series,
    group_key: str = "page_id",
    value_col: str = "views_total",
    out_name: str = "metric",
) -> pd.Series:
    out = (
        df.loc[mask]
        .groupby(group_key)[value_col]
        .sum()
        .rename(out_name)
    )
    return out


def build_page_level_dataset(pages: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
    out = pages.copy().set_index("page_id")

    # --------------------------------------------------------
    # Creation-anchored metrics
    # --------------------------------------------------------
    creation_day0 = merged["rel_day_creation"] == 0
    creation_post_30d = merged["rel_day_creation"].between(0, 29, inclusive="both")
    creation_post_90d = merged["rel_day_creation"].between(0, 89, inclusive="both")
    creation_m1 = merged["rel_day_creation"].between(0, 29, inclusive="both")
    creation_m2 = merged["rel_day_creation"].between(30, 59, inclusive="both")
    creation_m3 = merged["rel_day_creation"].between(60, 89, inclusive="both")

    out["views_on_creation_day"] = aggregate_views_for_mask(
        merged, creation_day0, out_name="views_on_creation_day"
    )
    out["views_from_creation_30d"] = aggregate_views_for_mask(
        merged, creation_post_30d, out_name="views_from_creation_30d"
    )
    out["views_from_creation_90d"] = aggregate_views_for_mask(
        merged, creation_post_90d, out_name="views_from_creation_90d"
    )
    out["views_from_creation_3mo"] = aggregate_views_for_mask(
        merged, merged["in_creation_3mo"], out_name="views_from_creation_3mo"
    )
    out["views_from_creation_month1"] = aggregate_views_for_mask(
        merged, creation_m1, out_name="views_from_creation_month1"
    )
    out["views_from_creation_month2"] = aggregate_views_for_mask(
        merged, creation_m2, out_name="views_from_creation_month2"
    )
    out["views_from_creation_month3"] = aggregate_views_for_mask(
        merged, creation_m3, out_name="views_from_creation_month3"
    )

    # --------------------------------------------------------
    # First-WV-anchored metrics
    # --------------------------------------------------------
    first_wv_pre_30d = merged["rel_day_first_wv"].between(-30, -1, inclusive="both")
    first_wv_post_30d = merged["rel_day_first_wv"].between(0, 29, inclusive="both")
    first_wv_post_90d = merged["rel_day_first_wv"].between(0, 89, inclusive="both")
    first_wv_m1 = merged["rel_day_first_wv"].between(0, 29, inclusive="both")
    first_wv_m2 = merged["rel_day_first_wv"].between(30, 59, inclusive="both")
    first_wv_m3 = merged["rel_day_first_wv"].between(60, 89, inclusive="both")

    out["views_pre_first_wv_30d"] = aggregate_views_for_mask(
        merged, first_wv_pre_30d, out_name="views_pre_first_wv_30d"
    )
    out["views_post_first_wv_30d"] = aggregate_views_for_mask(
        merged, first_wv_post_30d, out_name="views_post_first_wv_30d"
    )
    out["views_post_first_wv_90d"] = aggregate_views_for_mask(
        merged, first_wv_post_90d, out_name="views_post_first_wv_90d"
    )
    out["views_post_first_wv_3mo"] = aggregate_views_for_mask(
        merged, merged["in_first_wv_3mo"], out_name="views_post_first_wv_3mo"
    )
    out["views_post_first_wv_month1"] = aggregate_views_for_mask(
        merged, first_wv_m1, out_name="views_post_first_wv_month1"
    )
    out["views_post_first_wv_month2"] = aggregate_views_for_mask(
        merged, first_wv_m2, out_name="views_post_first_wv_month2"
    )
    out["views_post_first_wv_month3"] = aggregate_views_for_mask(
        merged, first_wv_m3, out_name="views_post_first_wv_month3"
    )

    # --------------------------------------------------------
    # Generic event-anchored metrics
    # event = first WV edit if available, else creation
    # --------------------------------------------------------
    event_pre_30d = merged["rel_day_event"].between(-30, -1, inclusive="both")
    event_post_30d = merged["rel_day_event"].between(0, 29, inclusive="both")
    event_post_90d = merged["rel_day_event"].between(0, 89, inclusive="both")
    event_m1 = merged["rel_day_event"].between(0, 29, inclusive="both")
    event_m2 = merged["rel_day_event"].between(30, 59, inclusive="both")
    event_m3 = merged["rel_day_event"].between(60, 89, inclusive="both")

    out["views_pre_event_30d"] = aggregate_views_for_mask(
        merged, event_pre_30d, out_name="views_pre_event_30d"
    )
    out["views_post_event_30d"] = aggregate_views_for_mask(
        merged, event_post_30d, out_name="views_post_event_30d"
    )
    out["views_post_event_90d"] = aggregate_views_for_mask(
        merged, event_post_90d, out_name="views_post_event_90d"
    )
    out["views_post_event_3mo"] = aggregate_views_for_mask(
        merged, merged["in_event_3mo"], out_name="views_post_event_3mo"
    )
    out["views_post_event_month1"] = aggregate_views_for_mask(
        merged, event_m1, out_name="views_post_event_month1"
    )
    out["views_post_event_month2"] = aggregate_views_for_mask(
        merged, event_m2, out_name="views_post_event_month2"
    )
    out["views_post_event_month3"] = aggregate_views_for_mask(
        merged, event_m3, out_name="views_post_event_month3"
    )

    # Fill absent metrics with zeros where appropriate
    view_cols = [c for c in out.columns if c.startswith("views_")]
    out[view_cols] = out[view_cols].fillna(0)

    # Optional convenience rates
    out["avg_daily_views_from_creation_30d"] = out["views_from_creation_30d"] / 30.0
    out["avg_daily_views_from_creation_90d"] = out["views_from_creation_90d"] / 90.0
    out["avg_daily_views_post_first_wv_30d"] = out["views_post_first_wv_30d"] / 30.0
    out["avg_daily_views_post_first_wv_90d"] = out["views_post_first_wv_90d"] / 90.0
    out["avg_daily_views_post_event_30d"] = out["views_post_event_30d"] / 30.0
    out["avg_daily_views_post_event_90d"] = out["views_post_event_90d"] / 90.0

    # Simple deltas for before/after analysis
    out["delta_views_event_post30_minus_pre30"] = (
        out["views_post_event_30d"] - out["views_pre_event_30d"]
    )
    out["delta_views_first_wv_post30_minus_pre30"] = (
        out["views_post_first_wv_30d"] - out["views_pre_first_wv_30d"]
    )

    out = out.reset_index()

    # Column order
    front_cols = [
        "page_id",
        "page_created_timestamp",
        "page_created_date",
        "created_month",
        "initial_wv_edit_timestamp",
        "first_wv_edit_date",
        "first_wv_month",
        "has_wv_edit",
        "wv_timestamp_available",
        "wv_at_creation",
        "wv_after_creation",
        "days_until_first_wv_edit",
        "event_time",
        "event_date",
        "event_month",
        "page_age_at_event_days",
        "event_type",
    ]
    metric_cols = [c for c in out.columns if c not in front_cols]
    out = out[front_cols + metric_cols]

    return out


# ============================================================
# Build event-study daily panel
# ============================================================

def build_event_daily_panel(
    merged: pd.DataFrame,
    pre_days: int,
    post_days: int,
) -> pd.DataFrame:
    panel = merged.loc[
        merged["rel_day_event"].between(-pre_days, post_days, inclusive="both"),
        [
            "page_id",
            "day",
            "views_total",
            "rel_day_event",
            "event_type",
            "event_date",
            "event_month",
            "page_created_date",
            "created_month",
            "has_wv_edit",
            "wv_at_creation",
            "wv_after_creation",
            "page_age_at_event_days",
        ],
    ].copy()

    panel = panel.rename(columns={"views_total": "views"})
    panel = panel.sort_values(["page_id", "rel_day_event", "day"]).reset_index(drop=True)
    return panel


# ============================================================
# Main
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--page-attributes-path",
        required=True,
        help="Path to page_attributes parquet",
    )
    ap.add_argument(
        "--pageviews-path",
        required=True,
        help="Path to pageviews parquet",
    )
    ap.add_argument(
        "--output-page-level-path",
        required=True,
        help="Path to output page-level parquet",
    )
    ap.add_argument(
        "--output-daily-panel-path",
        default=None,
        help="Optional path to output event-study daily panel parquet",
    )
    ap.add_argument(
        "--namespace",
        type=int,
        default=0,
        help="Namespace to include (default: 0)",
    )
    ap.add_argument(
        "--event-study-pre-days",
        type=int,
        default=30,
        help="Number of days before event to keep in daily panel (default: 30)",
    )
    ap.add_argument(
        "--event-study-post-days",
        type=int,
        default=90,
        help="Number of days after event to keep in daily panel (default: 90)",
    )

    args = ap.parse_args()

    print("[1/5] Loading page_attributes ...")
    pages = load_pages(
        page_attributes_path=args.page_attributes_path,
        namespace=args.namespace,
    )
    print(f"  pages after namespace/redirect filtering: {len(pages):,}")
    print(f"  pages with WV edit: {int(pages['has_wv_edit'].sum()):,}")
    print(f"  pages with WV at creation: {int(pages['wv_at_creation'].sum()):,}")
    print(f"  pages with WV after creation: {int(pages['wv_after_creation'].sum()):,}")

    print("[2/5] Loading pageviews ...")
    pv = load_pageviews(args.pageviews_path)
    print(f"  pageview rows: {len(pv):,}")

    print("[3/5] Merging pageviews with page event metadata ...")
    merged = build_pageview_event_frame(pages, pv)
    print(f"  merged rows: {len(merged):,}")

    print("[4/5] Building page-level analysis dataset ...")
    page_level = build_page_level_dataset(pages, merged)
    ensure_directory(args.output_page_level_path)
    page_level.to_parquet(args.output_page_level_path, index=False)
    print(f"  saved page-level dataset -> {args.output_page_level_path}")
    print(f"  page-level rows: {len(page_level):,}")

    if args.output_daily_panel_path:
        print("[5/5] Building event-study daily panel ...")
        daily_panel = build_event_daily_panel(
            merged=merged,
            pre_days=args.event_study_pre_days,
            post_days=args.event_study_post_days,
        )
        ensure_directory(args.output_daily_panel_path)
        daily_panel.to_parquet(args.output_daily_panel_path, index=False)
        print(f"  saved daily panel -> {args.output_daily_panel_path}")
        print(f"  daily panel rows: {len(daily_panel):,}")
    else:
        print("[5/5] Skipping daily panel (no output path provided)")

    print("\nDone.")

    print("\nOutput page-level columns:")
    print(page_level.columns.tolist())


if __name__ == "__main__":
    main()