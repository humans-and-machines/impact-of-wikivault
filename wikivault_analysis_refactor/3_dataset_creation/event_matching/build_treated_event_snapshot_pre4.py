#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


def setup_logger(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(),
        ],
        force=True,
    )


def require_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


def build_treated_event_snapshot_pre4(
    panel: pd.DataFrame,
    pages_base: pd.DataFrame,
    min_age_weeks: int = 4,
) -> tuple[pd.DataFrame, dict]:
    """
    Build one-row-per-treated-page snapshot dataset using:
    - lag_1 features
    - pre4 summary features

    Uses true page created_week from pages_base.parquet.

    Returns
    -------
    snapshot : pd.DataFrame
    summary : dict
        Build summary statistics.
    """
    panel_required = [
        "page_id",
        "week",
        "created_month",
        "pageviews_week",
        "nonbot_edits_week",
        "length_week_end",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
        "first_wv_edit_week",
        "has_wv_edit",
        "weeks_from_wv",
        "en_exists_at_creation",
    ]
    require_columns(panel, panel_required, "panel")

    pages_base_required = [
        "page_id",
        "created_week",
    ]
    require_columns(pages_base, pages_base_required, "pages_base")

    df = panel.copy()
    df["week"] = pd.to_datetime(df["week"], utc=True, errors="coerce")
    df["first_wv_edit_week"] = pd.to_datetime(df["first_wv_edit_week"], utc=True, errors="coerce")

    base = pages_base[["page_id", "created_week"]].copy()
    base["created_week"] = pd.to_datetime(base["created_week"], utc=True, errors="coerce")

    # Merge true created_week onto panel
    df = df.merge(base, on="page_id", how="left", validate="many_to_one")

    # Treated rows only
    treated = df.loc[
        df["has_wv_edit"] & df["first_wv_edit_week"].notna()
    ].copy()

    treated_page_count = treated["page_id"].nunique()

    # Event week is first WV week
    treated["event_week"] = treated["first_wv_edit_week"]

    # Page age at event (true created_week from pages_base)
    treated["page_age_at_event_weeks"] = (
        (treated["event_week"] - treated["created_week"]).dt.days // 7
    ).astype("Int64")
    treated["is_midlife_treated"] = treated["page_age_at_event_weeks"] >= min_age_weeks

    # Keep only pre4 support rows
    pre = treated.loc[treated["weeks_from_wv"].between(-4, -1, inclusive="both")].copy()
    treated_with_any_pre4_rows = pre["page_id"].nunique()

    # --------
    # Support
    # --------
    support = (
        pre.groupby("page_id", as_index=False)
        .agg(
            event_week=("event_week", "first"),
            created_week=("created_week", "first"),
            created_month=("created_month", "first"),
            en_exists_at_creation=("en_exists_at_creation", "first"),
            page_age_at_event_weeks=("page_age_at_event_weeks", "first"),
            is_midlife_treated=("is_midlife_treated", "first"),
            pre_weeks_observed=("week", "nunique"),
        )
    )
    support["has_full_pre4"] = support["pre_weeks_observed"].eq(4)

    # --------
    # lag_1
    # --------
    lag1 = pre.loc[pre["weeks_from_wv"] == -1, [
        "page_id",
        "pageviews_week",
        "nonbot_edits_week",
        "length_week_end",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
    ]].copy()

    lag1 = lag1.rename(columns={
        "pageviews_week": "pageviews_lag_1",
        "nonbot_edits_week": "nonbot_edits_lag_1",
        "length_week_end": "length_lag_1",
        "added_bytes_week": "added_bytes_lag_1",
        "removed_bytes_week": "removed_bytes_lag_1",
        "reverts_week": "reverts_lag_1",
    })

    # --------
    # pre4 summaries
    # --------
    pre["pageviews_active"] = (pre["pageviews_week"] > 0).astype("int64")
    pre["nonbot_edit_active"] = (pre["nonbot_edits_week"] > 0).astype("int64")
    pre["revert_any"] = (pre["reverts_week"] > 0).astype("int64")

    pre4 = (
        pre.groupby("page_id", as_index=False)
        .agg(
            pre4_pageviews_sum=("pageviews_week", "sum"),
            pre4_pageviews_mean=("pageviews_week", "mean"),
            pre4_pageviews_active_weeks=("pageviews_active", "sum"),

            pre4_nonbot_edits_sum=("nonbot_edits_week", "sum"),
            pre4_nonbot_edits_mean=("nonbot_edits_week", "mean"),
            pre4_nonbot_edit_active_weeks=("nonbot_edit_active", "sum"),

            pre4_added_bytes_sum=("added_bytes_week", "sum"),
            pre4_removed_bytes_sum=("removed_bytes_week", "sum"),

            pre4_reverts_sum=("reverts_week", "sum"),
            pre4_reverts_any=("revert_any", "max"),

            pre4_length_mean=("length_week_end", "mean"),
            pre4_length_last=("length_week_end", "last"),
        )
    )

    # --------
    # Merge all parts
    # --------
    snapshot = support.merge(lag1, on="page_id", how="left")
    snapshot = snapshot.merge(pre4, on="page_id", how="left")

    col_order = [
        "page_id",
        "event_week",
        "created_week",
        "created_month",
        "en_exists_at_creation",
        "page_age_at_event_weeks",
        "is_midlife_treated",
        "pre_weeks_observed",
        "has_full_pre4",

        "pageviews_lag_1",
        "nonbot_edits_lag_1",
        "length_lag_1",
        "added_bytes_lag_1",
        "removed_bytes_lag_1",
        "reverts_lag_1",

        "pre4_pageviews_sum",
        "pre4_pageviews_mean",
        "pre4_pageviews_active_weeks",

        "pre4_nonbot_edits_sum",
        "pre4_nonbot_edits_mean",
        "pre4_nonbot_edit_active_weeks",

        "pre4_added_bytes_sum",
        "pre4_removed_bytes_sum",

        "pre4_reverts_sum",
        "pre4_reverts_any",

        "pre4_length_mean",
        "pre4_length_last",
    ]
    snapshot = snapshot[col_order].copy()

    if snapshot["page_id"].duplicated().any():
        raise ValueError("Snapshot has duplicate page_id rows.")

    # Summary
    full_pre4_count = int(snapshot["has_full_pre4"].sum())
    incomplete_pre4_count = int((~snapshot["has_full_pre4"]).sum())

    midlife_mask = snapshot["is_midlife_treated"].fillna(False)
    midlife_count = int(midlife_mask.sum())
    midlife_full_pre4_count = int((midlife_mask & snapshot["has_full_pre4"]).sum())

    summary = {
        "treated_pages_total": int(treated_page_count),
        "treated_pages_with_any_pre4_rows": int(treated_with_any_pre4_rows),
        "snapshot_rows": int(len(snapshot)),
        "treated_pages_missing_entire_pre4_window": int(treated_page_count - treated_with_any_pre4_rows),
        "has_full_pre4_count": full_pre4_count,
        "has_full_pre4_share": float(full_pre4_count / len(snapshot)) if len(snapshot) > 0 else 0.0,
        "incomplete_pre4_count": incomplete_pre4_count,

        "midlife_threshold_weeks": int(min_age_weeks),
        f"midlife_treated_count_age_ge_{min_age_weeks}": midlife_count,
        f"midlife_treated_share_age_ge_{min_age_weeks}": float(midlife_count / len(snapshot)) if len(snapshot) > 0 else 0.0,
        f"midlife_full_pre4_count_age_ge_{min_age_weeks}": midlife_full_pre4_count,
        f"midlife_full_pre4_share_within_snapshot_age_ge_{min_age_weeks}": float(midlife_full_pre4_count / len(snapshot)) if len(snapshot) > 0 else 0.0,
        f"midlife_full_pre4_share_within_midlife_age_ge_{min_age_weeks}": float(midlife_full_pre4_count / midlife_count) if midlife_count > 0 else 0.0,
    }

    return snapshot, summary


def log_snapshot_summary(
    snapshot: pd.DataFrame,
    summary: dict,
    min_age_weeks: int,
) -> None:
    logging.info("=== Snapshot build summary ===")
    for k, v in summary.items():
        if isinstance(v, float):
            logging.info("%s: %.4f", k, v)
        else:
            logging.info("%s: %s", k, f"{v:,}")

    logging.info("")
    logging.info("=== pre_weeks_observed distribution ===")
    logging.info("\n%s", snapshot["pre_weeks_observed"].value_counts(dropna=False).sort_index().to_string())

    logging.info("")
    logging.info("=== has_full_pre4 distribution ===")
    logging.info("\n%s", snapshot["has_full_pre4"].value_counts(dropna=False).to_string())

    logging.info("")
    logging.info(f"=== is_midlife_treated (age >= {min_age_weeks}) distribution ===")
    logging.info("\n%s", snapshot["is_midlife_treated"].value_counts(dropna=False).to_string())

    logging.info("")
    logging.info("=== page_age_at_event_weeks summary ===")
    logging.info("\n%s", snapshot["page_age_at_event_weeks"].describe().to_string())

    missing_cols = [
        "pageviews_lag_1",
        "nonbot_edits_lag_1",
        "length_lag_1",
        "pre4_pageviews_mean",
        "pre4_nonbot_edits_sum",
        "pre4_length_last",
    ]

    missing_df = pd.DataFrame({
        "column": missing_cols,
        "missing_share": [snapshot[c].isna().mean() for c in missing_cols],
        "missing_count": [int(snapshot[c].isna().sum()) for c in missing_cols],
    })

    logging.info("")
    logging.info("=== Missingness in key snapshot features ===")
    logging.info("\n%s", missing_df.to_string(index=False))

    logging.info("")
    logging.info("=== Numeric summary (selected columns) ===")
    desc_cols = [
        "page_age_at_event_weeks",
        "pre_weeks_observed",
        "pageviews_lag_1",
        "nonbot_edits_lag_1",
        "length_lag_1",
        "pre4_pageviews_mean",
        "pre4_nonbot_edits_sum",
        "pre4_removed_bytes_sum",
        "pre4_reverts_sum",
        "pre4_length_last",
    ]
    logging.info("\n%s", snapshot[desc_cols].describe().to_string())

    mid = snapshot.loc[snapshot["is_midlife_treated"]].copy()
    logging.info("")
    logging.info(f"=== Mid-life treated subset (age >= {min_age_weeks}) ===")
    logging.info("rows: %s", f"{len(mid):,}")
    if len(mid) > 0:
        logging.info("\n%s", mid["has_full_pre4"].value_counts(dropna=False).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build treated event snapshot dataset using lag_1 + pre4 features."
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        required=True,
        help="Path to final_page_week_panel.parquet",
    )
    parser.add_argument(
        "--pages-base-path",
        type=Path,
        required=True,
        help="Path to pages_base.parquet",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        required=True,
        help="Path to save treated_event_snapshot_pre4.parquet",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        required=True,
        help="Path to save build log",
    )
    parser.add_argument(
        "--min-age-weeks",
        type=int,
        default=4,
        help="Threshold for defining mid-life treated pages. Default: 4",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_path)

    logging.info("Loading panel from: %s", args.panel_path)
    panel = pd.read_parquet(args.panel_path)
    logging.info("Panel shape: %s rows x %s cols", f"{len(panel):,}", panel.shape[1])

    logging.info("Loading pages_base from: %s", args.pages_base_path)
    pages_base = pd.read_parquet(args.pages_base_path)
    logging.info("pages_base shape: %s rows x %s cols", f"{len(pages_base):,}", pages_base.shape[1])

    snapshot, summary = build_treated_event_snapshot_pre4(
        panel=panel,
        pages_base=pages_base,
        min_age_weeks=args.min_age_weeks,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_parquet(args.output_path, index=False)

    logging.info("Saved snapshot to: %s", args.output_path)
    logging.info("Snapshot shape: %s rows x %s cols", f"{len(snapshot):,}", snapshot.shape[1])
    logging.info("Columns: %s", list(snapshot.columns))
    logging.info("")

    log_snapshot_summary(
        snapshot=snapshot,
        summary=summary,
        min_age_weeks=args.min_age_weeks,
    )


if __name__ == "__main__":
    main()