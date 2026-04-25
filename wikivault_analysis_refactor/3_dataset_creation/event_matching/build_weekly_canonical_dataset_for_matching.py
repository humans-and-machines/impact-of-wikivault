#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build page-week panel for WikiVault downstream editing analysis.

This script builds a page-week panel with one row per (page_id, week), including:
- page-level treatment timing
- weekly flow variables
- end-of-week page length
- English-page existence by week

Current outputs
---------------
page_id
week
created_month
pageviews_week
nonbot_edits_week
length_week_end
added_bytes_week
removed_bytes_week
reverts_week
first_wv_edit_week
has_wv_edit
weeks_from_wv
en_exists_at_creation
en_exists_by_week
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import re

# ============================================================
# Helpers
# ============================================================

TEMP_ACCOUNT_PATTERN = re.compile(r"^~20\d{2}-")

def floor_to_monday(ts: pd.Series) -> pd.Series:
    """
    Floor timestamps to Monday-based week starts in UTC.
    """
    ts = pd.to_datetime(ts, utc=True, errors="coerce")
    return ts.dt.floor("D") - pd.to_timedelta(ts.dt.weekday, unit="D")


def require_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


def as_utc_timestamp(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tz is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


# ============================================================
# Step 1. Build page-level base table
# ============================================================

def build_pages_base(page_attributes: pd.DataFrame) -> pd.DataFrame:
    required = [
        "page_id",
        "page_namespace",
        "page_is_redirect",
        "page_created_timestamp",
        "initial_wv_edit_timestamp",
        "wv_edited",
        "en_page_creation_timestamp",
    ]
    require_columns(page_attributes, required, "page_attributes")

    pages = page_attributes.copy()

    pages = pages.loc[
        (pages["page_namespace"] == 0) &
        (~pages["page_is_redirect"].fillna(False))
    ].copy()

    pages["created_date"] = pd.to_datetime(
        pages["page_created_timestamp"], utc=True, errors="coerce"
    )
    pages["first_wv_edit_date"] = pd.to_datetime(
        pages["initial_wv_edit_timestamp"], utc=True, errors="coerce"
    )
    pages["en_page_creation_timestamp"] = pd.to_datetime(
        pages["en_page_creation_timestamp"], utc=True, errors="coerce"
    )

    pages = pages.loc[pages["created_date"].notna()].copy()

    pages["created_week"] = floor_to_monday(pages["created_date"])
    pages["created_month"] = pages["created_date"].dt.strftime("%Y-%m")

    pages["has_wv_edit"] = (
        pages["first_wv_edit_date"].notna() |
        pages["wv_edited"].fillna(False).astype(bool)
    )
    pages["first_wv_edit_week"] = floor_to_monday(pages["first_wv_edit_date"])

    pages["en_exists_at_creation"] = (
        pages["en_page_creation_timestamp"].notna() &
        (pages["en_page_creation_timestamp"] <= pages["created_date"])
    )

    out = pages[
        [
            "page_id",
            "created_date",
            "created_week",
            "created_month",
            "has_wv_edit",
            "first_wv_edit_date",
            "first_wv_edit_week",
            "en_page_creation_timestamp",
            "en_exists_at_creation",
        ]
    ].drop_duplicates(subset=["page_id"]).copy()

    if out["page_id"].duplicated().any():
        raise ValueError("pages_base has duplicate page_id rows.")

    return out


# ============================================================
# Step 2. Panel-end inference + week calendar + skeleton
# ============================================================

def infer_panel_end_from_pageviews(pageviews: pd.DataFrame) -> pd.Timestamp:
    require_columns(pageviews, ["day"], "pageviews")
    day = pd.to_datetime(pageviews["day"], utc=True, errors="coerce")
    if day.notna().sum() == 0:
        raise ValueError("pageviews has no valid `day` values.")
    latest_day = day.max()
    return floor_to_monday(pd.Series([latest_day])).iloc[0]


def infer_panel_end_from_edits(edits: pd.DataFrame) -> pd.Timestamp:
    require_columns(edits, ["timestamp"], "edits")
    ts = pd.to_datetime(edits["timestamp"], utc=True, errors="coerce")
    if ts.notna().sum() == 0:
        raise ValueError("edits has no valid `timestamp` values.")
    latest_ts = ts.max()
    return floor_to_monday(pd.Series([latest_ts])).iloc[0]


def infer_common_panel_end(
    pageviews: pd.DataFrame,
    edits: pd.DataFrame,
) -> pd.Timestamp:
    pv_end = infer_panel_end_from_pageviews(pageviews)
    ed_end = infer_panel_end_from_edits(edits)
    return min(pv_end, ed_end)


def build_week_calendar(
    panel_start: str | pd.Timestamp,
    panel_end: str | pd.Timestamp,
) -> pd.DataFrame:
    panel_start = floor_to_monday(pd.Series([as_utc_timestamp(panel_start)])).iloc[0]
    panel_end = floor_to_monday(pd.Series([as_utc_timestamp(panel_end)])).iloc[0]

    if panel_end < panel_start:
        raise ValueError("panel_end must be on or after panel_start.")

    weeks = pd.date_range(
        start=panel_start,
        end=panel_end,
        freq="W-MON",
        tz="UTC",
    )
    return pd.DataFrame({"week": weeks})


def expand_pages_to_week_skeleton(
    pages_base: pd.DataFrame,
    week_calendar: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(
        pages_base,
        [
            "page_id",
            "created_week",
            "created_month",
            "has_wv_edit",
            "first_wv_edit_week",
            "en_exists_at_creation",
            "en_page_creation_timestamp",
        ],
        "pages_base",
    )
    require_columns(week_calendar, ["week"], "week_calendar")

    pages = pages_base.copy()
    weeks = week_calendar.copy()

    panel_start_week = weeks["week"].min()
    panel_end_week = weeks["week"].max()

    pages = pages.loc[pages["created_week"] <= panel_end_week].copy()

    pages["__tmp_key"] = 1
    weeks["__tmp_key"] = 1
    skeleton = pages.merge(weeks, on="__tmp_key", how="inner").drop(columns="__tmp_key")

    skeleton["effective_start_week"] = skeleton["created_week"].where(
        skeleton["created_week"] >= panel_start_week,
        panel_start_week,
    )

    skeleton = skeleton.loc[
        (skeleton["week"] >= skeleton["effective_start_week"]) &
        (skeleton["week"] <= panel_end_week)
    ].copy()

    diff_days = (skeleton["week"] - skeleton["first_wv_edit_week"]).dt.days
    skeleton["weeks_from_wv"] = pd.Series(
        np.where(
            skeleton["first_wv_edit_week"].notna(),
            diff_days // 7,
            np.nan,
        ),
        index=skeleton.index,
    ).astype("Int64")

    out = skeleton[
        [
            "page_id",
            "week",
            "created_month",
            "has_wv_edit",
            "first_wv_edit_week",
            "weeks_from_wv",
            "en_exists_at_creation",
            "en_page_creation_timestamp",
        ]
    ].copy()

    if out.duplicated(subset=["page_id", "week"]).any():
        raise ValueError("page-week skeleton has duplicate (page_id, week) rows.")

    return out


# ============================================================
# Step 3. Weekly flow components
# ============================================================

def build_weekly_pageviews(pageviews: pd.DataFrame) -> pd.DataFrame:
    required = ["day", "page_id", "views_total"]
    require_columns(pageviews, required, "pageviews")

    pv = pageviews.copy()
    pv["day"] = pd.to_datetime(pv["day"], utc=True, errors="coerce")
    pv = pv.loc[pv["day"].notna()].copy()

    pv["week"] = floor_to_monday(pv["day"])
    pv["views_total"] = pd.to_numeric(pv["views_total"], errors="coerce").fillna(0)

    weekly = (
        pv.groupby(["page_id", "week"], as_index=False)["views_total"]
        .sum()
        .rename(columns={"views_total": "pageviews_week"})
    )
    weekly["pageviews_week"] = weekly["pageviews_week"].astype("int64")
    return weekly


def build_weekly_edit_aggregates(edits: pd.DataFrame) -> pd.DataFrame:
    required = ["page_id", "timestamp", "delta_bytes", "is_bot"]
    require_columns(edits, required, "edits")

    rev = edits.copy()
    rev["timestamp"] = pd.to_datetime(rev["timestamp"], utc=True, errors="coerce")
    rev = rev.loc[rev["timestamp"].notna()].copy()

    rev["week"] = floor_to_monday(rev["timestamp"])
    rev["is_bot"] = rev["is_bot"].fillna(False).astype(bool)
    rev["delta_bytes"] = pd.to_numeric(rev["delta_bytes"], errors="coerce").fillna(0)

    rev_nb = rev.loc[~rev["is_bot"]].copy()

    rev_nb["is_nonbot_edit"] = 1
    rev_nb["added_bytes_component"] = rev_nb["delta_bytes"].clip(lower=0)
    rev_nb["removed_bytes_component"] = -rev_nb["delta_bytes"].clip(upper=0)

    weekly = (
        rev_nb.groupby(["page_id", "week"], as_index=False)
        .agg(
            nonbot_edits_week=("is_nonbot_edit", "sum"),
            added_bytes_week=("added_bytes_component", "sum"),
            removed_bytes_week=("removed_bytes_component", "sum"),
        )
    )

    weekly["nonbot_edits_week"] = weekly["nonbot_edits_week"].astype("int64")
    weekly["added_bytes_week"] = weekly["added_bytes_week"].astype("int64")
    weekly["removed_bytes_week"] = weekly["removed_bytes_week"].astype("int64")
    return weekly

def build_weekly_logged_in_editor_counts(edits: pd.DataFrame) -> pd.DataFrame:
    """
    Count unique logged-in non-bot editors per page-week.

    Logged-in editor definition:
    - user_id is not null
    - user_text is not a temp account, e.g. ^~20\\d{2}-
    - is_bot == False
    """
    required = ["page_id", "timestamp", "user_id", "user_text", "is_bot"]
    require_columns(edits, required, "edits")

    rev = edits.copy()
    rev["timestamp"] = pd.to_datetime(rev["timestamp"], utc=True, errors="coerce")
    rev = rev.loc[rev["timestamp"].notna()].copy()

    rev["week"] = floor_to_monday(rev["timestamp"])
    rev["is_bot"] = rev["is_bot"].fillna(False).astype(bool)

    rev["user_text"] = rev["user_text"].astype("string")
    rev["is_temp_account"] = rev["user_text"].str.match(TEMP_ACCOUNT_PATTERN, na=False)

    rev_logged_in = rev.loc[
        (~rev["is_bot"]) &
        (rev["user_id"].notna()) &
        (~rev["is_temp_account"])
    ].copy()

    weekly = (
        rev_logged_in.groupby(["page_id", "week"], as_index=False)
        .agg(unique_logged_in_editors_week=("user_id", "nunique"))
    )

    weekly["unique_logged_in_editors_week"] = weekly["unique_logged_in_editors_week"].astype("int64")
    return weekly

def build_weekly_reverts_sha1(edits: pd.DataFrame) -> pd.DataFrame:
    """
    A revision is counted as a revert-like action if its sha1 matches
    any earlier sha1 observed on the same page.
    """
    required = ["page_id", "timestamp", "sha1"]
    require_columns(edits, required, "edits")

    rev = edits.copy()
    rev["timestamp"] = pd.to_datetime(rev["timestamp"], utc=True, errors="coerce")
    rev = rev.loc[rev["timestamp"].notna()].copy()

    rev["sha1"] = rev["sha1"].astype("string").str.strip()
    rev = rev.loc[rev["sha1"].notna() & (rev["sha1"] != "")].copy()

    rev["week"] = floor_to_monday(rev["timestamp"])
    rev = rev.sort_values(["page_id", "timestamp"]).copy()

    rev["is_revert_like"] = rev.duplicated(subset=["page_id", "sha1"]).astype("int64")

    weekly = (
        rev.groupby(["page_id", "week"], as_index=False)
        .agg(reverts_week=("is_revert_like", "sum"))
    )
    weekly["reverts_week"] = weekly["reverts_week"].astype("int64")
    return weekly


def merge_flow_components_onto_panel(
    skeleton: pd.DataFrame,
    weekly_pageviews: pd.DataFrame,
    weekly_edits: pd.DataFrame,
    weekly_reverts: pd.DataFrame,
    weekly_logged_in_editors: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(skeleton, ["page_id", "week"], "skeleton")
    require_columns(weekly_pageviews, ["page_id", "week", "pageviews_week"], "weekly_pageviews")
    require_columns(
        weekly_edits,
        ["page_id", "week", "nonbot_edits_week", "added_bytes_week", "removed_bytes_week"],
        "weekly_edits",
    )
    require_columns(weekly_reverts, ["page_id", "week", "reverts_week"], "weekly_reverts")
    require_columns(
        weekly_logged_in_editors,
        ["page_id", "week", "unique_logged_in_editors_week"],
        "weekly_logged_in_editors",
    )

    out = (
        skeleton
        .merge(weekly_pageviews, on=["page_id", "week"], how="left")
        .merge(weekly_edits, on=["page_id", "week"], how="left")
        .merge(weekly_reverts, on=["page_id", "week"], how="left")
        .merge(weekly_logged_in_editors, on=["page_id", "week"], how="left")
    )

    fill_zero_cols = [
        "pageviews_week",
        "nonbot_edits_week",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
        "unique_logged_in_editors_week",
    ]
    for col in fill_zero_cols:
        out[col] = out[col].fillna(0).astype("int64")

    return out

# ============================================================
# Step 4. length_week_end
# ============================================================

def build_weekly_length_last_observed(edits: pd.DataFrame) -> pd.DataFrame:
    required = ["page_id", "timestamp", "bytes"]
    require_columns(edits, required, "edits")

    rev = edits.copy()
    rev["timestamp"] = pd.to_datetime(rev["timestamp"], utc=True, errors="coerce")
    rev = rev.loc[rev["timestamp"].notna()].copy()

    rev["bytes"] = pd.to_numeric(rev["bytes"], errors="coerce")
    rev = rev.loc[rev["bytes"].notna()].copy()

    rev["week"] = floor_to_monday(rev["timestamp"])
    rev = rev.sort_values(["page_id", "week", "timestamp"])

    weekly_last = (
        rev.groupby(["page_id", "week"], as_index=False)
        .tail(1)[["page_id", "week", "bytes"]]
        .rename(columns={"bytes": "observed_length_week_end"})
        .reset_index(drop=True)
    )

    weekly_last["observed_length_week_end"] = weekly_last["observed_length_week_end"].astype("int64")
    return weekly_last


def build_prepanel_length_seed(
    edits: pd.DataFrame,
    panel_start: str | pd.Timestamp,
) -> pd.DataFrame:
    required = ["page_id", "timestamp", "bytes"]
    require_columns(edits, required, "edits")

    panel_start = as_utc_timestamp(panel_start)

    rev = edits.copy()
    rev["timestamp"] = pd.to_datetime(rev["timestamp"], utc=True, errors="coerce")
    rev["bytes"] = pd.to_numeric(rev["bytes"], errors="coerce")

    rev = rev.loc[
        rev["timestamp"].notna() &
        rev["bytes"].notna() &
        (rev["timestamp"] < panel_start)
    ].copy()

    if rev.empty:
        return pd.DataFrame(columns=["page_id", "prepanel_length_seed"])

    rev = rev.sort_values(["page_id", "timestamp"])

    seed = (
        rev.groupby("page_id", as_index=False)
        .tail(1)[["page_id", "bytes"]]
        .rename(columns={"bytes": "prepanel_length_seed"})
        .reset_index(drop=True)
    )

    seed["prepanel_length_seed"] = seed["prepanel_length_seed"].astype("int64")
    return seed


def merge_length_onto_panel(
    panel: pd.DataFrame,
    weekly_length_observed: pd.DataFrame,
    prepanel_length_seed: pd.DataFrame,
) -> pd.DataFrame:
    require_columns(panel, ["page_id", "week"], "panel")
    require_columns(
        weekly_length_observed,
        ["page_id", "week", "observed_length_week_end"],
        "weekly_length_observed",
    )
    require_columns(
        prepanel_length_seed,
        ["page_id", "prepanel_length_seed"],
        "prepanel_length_seed",
    )

    out = panel.merge(
        weekly_length_observed,
        on=["page_id", "week"],
        how="left",
    )

    out = out.merge(
        prepanel_length_seed,
        on="page_id",
        how="left",
    )

    out = out.sort_values(["page_id", "week"]).copy()

    out["length_seeded"] = out["observed_length_week_end"]
    missing_obs = out["length_seeded"].isna()
    out.loc[missing_obs, "length_seeded"] = out.loc[missing_obs, "prepanel_length_seed"]

    out["length_week_end"] = (
        out.groupby("page_id")["length_seeded"].ffill()
    ).astype("Int64")

    out = out.drop(columns=["observed_length_week_end", "prepanel_length_seed", "length_seeded"])
    return out


# ============================================================
# Step 5. en_exists_by_week
# ============================================================

def add_en_exists_by_week(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Add time-varying indicator for whether the English page exists by the end of the given week.

    Interpretation:
    - row labeled `week = Monday`
    - existence evaluated by end of that week, i.e. before next Monday
    """
    require_columns(
        panel,
        ["week", "en_page_creation_timestamp", "en_exists_at_creation"],
        "panel",
    )

    out = panel.copy()
    week_end_exclusive = out["week"] + pd.Timedelta(days=7)

    out["en_exists_by_week"] = (
        out["en_page_creation_timestamp"].notna() &
        (out["en_page_creation_timestamp"] < week_end_exclusive)
    )

    # Safety: if English existed at page creation, it should exist in all panel weeks
    out.loc[out["en_exists_at_creation"], "en_exists_by_week"] = True

    return out


# ============================================================
# Step 6. Validation
# ============================================================

def run_validation_checks(
    panel: pd.DataFrame,
    panel_start: str | pd.Timestamp,
    panel_end: pd.Timestamp,
) -> None:
    """
    Run integrity and sanity checks on the final panel.
    Raises ValueError on failed checks.
    """
    required = [
        "page_id",
        "week",
        "has_wv_edit",
        "first_wv_edit_week",
        "unique_logged_in_editors_week",
        "weeks_from_wv",
        "en_exists_at_creation",
        "en_exists_by_week",
        "pageviews_week",
        "nonbot_edits_week",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
        "length_week_end",
    ]
    require_columns(panel, required, "panel")

    panel_start = floor_to_monday(pd.Series([as_utc_timestamp(panel_start)])).iloc[0]
    panel_end = floor_to_monday(pd.Series([as_utc_timestamp(panel_end)])).iloc[0]

    # 1. Unique key
    if panel.duplicated(subset=["page_id", "week"]).any():
        dup_count = int(panel.duplicated(subset=["page_id", "week"]).sum())
        raise ValueError(f"Panel has duplicate (page_id, week) rows: {dup_count}")

    # 2. Week range within declared panel bounds
    if panel["week"].min() < panel_start:
        raise ValueError("Panel contains weeks earlier than panel_start.")
    if panel["week"].max() > panel_end:
        raise ValueError("Panel contains weeks later than panel_end.")

    # 3. weeks_from_wv consistency
    wv_mask = panel["first_wv_edit_week"].notna()
    expected_weeks_from_wv = (
        (panel.loc[wv_mask, "week"] - panel.loc[wv_mask, "first_wv_edit_week"]).dt.days // 7
    ).astype("Int64")

    actual_weeks_from_wv = panel.loc[wv_mask, "weeks_from_wv"].astype("Int64")
    if not expected_weeks_from_wv.equals(actual_weeks_from_wv):
        raise ValueError("weeks_from_wv is inconsistent with week and first_wv_edit_week.")

    if panel.loc[~wv_mask, "weeks_from_wv"].notna().any():
        raise ValueError("weeks_from_wv should be NA when first_wv_edit_week is missing.")

    # 4. has_wv_edit consistency
    if panel.loc[panel["first_wv_edit_week"].notna(), "has_wv_edit"].eq(False).any():
        raise ValueError("Some rows have first_wv_edit_week present but has_wv_edit=False.")

    # 5. en_exists_at_creation implies en_exists_by_week
    bad_en_creation = panel["en_exists_at_creation"] & (~panel["en_exists_by_week"])
    if bad_en_creation.any():
        raise ValueError(
            "Found rows where en_exists_at_creation=True but en_exists_by_week=False."
        )

    # 6. en_exists_by_week should be monotonic within page
    en_monotonic = (
        panel.sort_values(["page_id", "week"])
        .groupby("page_id")["en_exists_by_week"]
        .apply(lambda s: s.astype(int).diff().fillna(0).ge(0).all())
    )
    if not bool(en_monotonic.all()):
        raise ValueError("en_exists_by_week is not monotonic within at least one page.")

    # 7. Nonnegative flow variables
    nonnegative_cols = [
        "pageviews_week",
        "nonbot_edits_week",
        "unique_logged_in_editors_week",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
    ]
    for col in nonnegative_cols:
        if (panel[col] < 0).any():
            raise ValueError(f"{col} contains negative values.")

    # 8. length_week_end should not be negative when present
    if panel["length_week_end"].dropna().lt(0).any():
        raise ValueError("length_week_end contains negative values.")

    # 9. Optional soft checks printed as warnings
    missing_length_share = float(panel["length_week_end"].isna().mean())
    print(f"[validation] Missing share of length_week_end: {missing_length_share:.4%}")

    zero_view_share = float((panel["pageviews_week"] == 0).mean())
    print(f"[validation] Share of zero-pageview weeks: {zero_view_share:.4%}")

    zero_edit_share = float((panel["nonbot_edits_week"] == 0).mean())
    print(f"[validation] Share of zero-nonbot-edit weeks: {zero_edit_share:.4%}")

    print("[validation] All hard checks passed.")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build page-week panel for WikiVault downstream editing analysis."
    )
    parser.add_argument(
        "--page-attributes-path",
        type=Path,
        required=True,
        help="Path to page_attributes parquet",
    )
    parser.add_argument(
        "--pageviews-path",
        type=Path,
        required=True,
        help="Path to pageviews parquet",
    )
    parser.add_argument(
        "--edits-path",
        type=Path,
        required=True,
        help="Path to edits parquet",
    )
    parser.add_argument(
        "--panel-start",
        type=str,
        default="2025-01-01",
        help="Inclusive panel start date (UTC). Default: 2025-01-01",
    )
    parser.add_argument(
        "--output-pages-base-path",
        type=Path,
        required=True,
        help="Path to save intermediate pages_base parquet",
    )
    parser.add_argument(
        "--output-skeleton-path",
        type=Path,
        required=True,
        help="Path to save intermediate page-week skeleton parquet",
    )
    parser.add_argument(
        "--output-panel-path",
        type=Path,
        required=True,
        help="Path to save final page-week panel parquet",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Step 1
    page_attributes = pd.read_parquet(args.page_attributes_path)
    pages_base = build_pages_base(page_attributes)
    args.output_pages_base_path.parent.mkdir(parents=True, exist_ok=True)
    pages_base.to_parquet(args.output_pages_base_path, index=False)

    # Load source tables
    pageviews = pd.read_parquet(args.pageviews_path)
    edits = pd.read_parquet(args.edits_path)

    # Step 2
    panel_end = infer_common_panel_end(pageviews=pageviews, edits=edits)
    week_calendar = build_week_calendar(
        panel_start=args.panel_start,
        panel_end=panel_end,
    )
    skeleton = expand_pages_to_week_skeleton(
        pages_base=pages_base,
        week_calendar=week_calendar,
    )
    args.output_skeleton_path.parent.mkdir(parents=True, exist_ok=True)
    skeleton.to_parquet(args.output_skeleton_path, index=False)

    # Step 3: build and merge flow components
    weekly_pageviews = build_weekly_pageviews(pageviews)
    weekly_edits = build_weekly_edit_aggregates(edits)
    weekly_reverts = build_weekly_reverts_sha1(edits)
    weekly_logged_in_editors = build_weekly_logged_in_editor_counts(edits)


    panel = merge_flow_components_onto_panel(
        skeleton=skeleton,
        weekly_pageviews=weekly_pageviews,
        weekly_edits=weekly_edits,
        weekly_reverts=weekly_reverts,
        weekly_logged_in_editors=weekly_logged_in_editors,
    )

    # Step 4: add length
    weekly_length_observed = build_weekly_length_last_observed(edits)
    prepanel_length_seed = build_prepanel_length_seed(
        edits=edits,
        panel_start=args.panel_start,
    )
    panel = merge_length_onto_panel(
        panel=panel,
        weekly_length_observed=weekly_length_observed,
        prepanel_length_seed=prepanel_length_seed,
    )

    # Step 5: add English existence by week
    panel = add_en_exists_by_week(panel)

    # Optional cleanup: final output schema only
    panel = panel[
        [
            "page_id",
            "week",
            "created_month",
            "pageviews_week",
            "nonbot_edits_week",
            "length_week_end",
            "added_bytes_week",
            "removed_bytes_week",
            "reverts_week",
            "unique_logged_in_editors_week",
            "first_wv_edit_week",
            "has_wv_edit",
            "weeks_from_wv",
            "en_exists_at_creation",
            "en_exists_by_week",
        ]
    ].copy()

    # Step 6: validation
    run_validation_checks(
        panel=panel,
        panel_start=args.panel_start,
        panel_end=panel_end,
    )

    args.output_panel_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.output_panel_path, index=False)

    print("Saved pages_base:")
    print(args.output_pages_base_path)
    print("pages_base shape:", pages_base.shape)
    print()

    print("Inferred common panel end:")
    print(panel_end)
    print()

    print("Saved skeleton:")
    print(args.output_skeleton_path)
    print("skeleton shape:", skeleton.shape)
    print()

    print("Saved final panel:")
    print(args.output_panel_path)
    print("panel shape:", panel.shape)
    print()

    print("Panel columns:")
    print(list(panel.columns))
    print()

    print("Week range:")
    print(panel["week"].min(), "->", panel["week"].max())
    print()

    print("Summary:")
    print(panel[[
        "pageviews_week",
        "nonbot_edits_week",
        "unique_logged_in_editors_week",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
    ]].describe())
    print()

    print("length_week_end summary:")
    print(panel["length_week_end"].describe())


if __name__ == "__main__":
    main()