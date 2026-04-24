#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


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


def floor_to_monday(ts: pd.Series) -> pd.Series:
    ts = pd.to_datetime(ts, utc=True, errors="coerce")
    return ts.dt.floor("D") - pd.to_timedelta(ts.dt.weekday, unit="D")


def run_validation_checks(
    panel: pd.DataFrame,
    panel_start: str | pd.Timestamp,
    panel_end: str | pd.Timestamp | None = None,
) -> None:
    required = [
        "page_id",
        "week",
        "has_wv_edit",
        "first_wv_edit_week",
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

    panel = panel.copy()
    panel["week"] = pd.to_datetime(panel["week"], utc=True, errors="coerce")
    panel["first_wv_edit_week"] = pd.to_datetime(
        panel["first_wv_edit_week"], utc=True, errors="coerce"
    )

    panel_start_ts = floor_to_monday(pd.Series([as_utc_timestamp(panel_start)])).iloc[0]
    if panel_end is None:
        panel_end_ts = panel["week"].max()
    else:
        panel_end_ts = floor_to_monday(pd.Series([as_utc_timestamp(panel_end)])).iloc[0]

    print("=== Validation start ===")
    print(f"panel_start: {panel_start_ts}")
    print(f"panel_end:   {panel_end_ts}")
    print(f"rows:        {len(panel):,}")
    print()

    # 1. Unique key
    dup_count = int(panel.duplicated(subset=["page_id", "week"]).sum())
    print(f"[1] Duplicate (page_id, week) rows: {dup_count:,}")
    if dup_count > 0:
        raise ValueError(f"Panel has duplicate (page_id, week) rows: {dup_count:,}")

    # 2. Week range
    min_week = panel["week"].min()
    max_week = panel["week"].max()
    print(f"[2] Observed week range: {min_week} -> {max_week}")
    if min_week < panel_start_ts:
        raise ValueError("Panel contains weeks earlier than panel_start.")
    if max_week > panel_end_ts:
        raise ValueError("Panel contains weeks later than panel_end.")

    # 3. weeks_from_wv consistency
    wv_mask = panel["first_wv_edit_week"].notna()
    expected = ((panel.loc[wv_mask, "week"] - panel.loc[wv_mask, "first_wv_edit_week"]).dt.days // 7).astype("Int64")
    actual = panel.loc[wv_mask, "weeks_from_wv"].astype("Int64")

    mismatch_count = int((expected != actual).sum())
    print(f"[3] weeks_from_wv mismatches among WV rows: {mismatch_count:,}")
    if mismatch_count > 0:
        raise ValueError("weeks_from_wv is inconsistent with week and first_wv_edit_week.")

    nonwv_bad = int(panel.loc[~wv_mask, "weeks_from_wv"].notna().sum())
    print(f"[3b] Non-WV rows with non-null weeks_from_wv: {nonwv_bad:,}")
    if nonwv_bad > 0:
        raise ValueError("weeks_from_wv should be NA when first_wv_edit_week is missing.")

    # 4. has_wv_edit consistency
    bad_has_wv = int(panel.loc[panel["first_wv_edit_week"].notna(), "has_wv_edit"].eq(False).sum())
    print(f"[4] Rows with first_wv_edit_week present but has_wv_edit=False: {bad_has_wv:,}")
    if bad_has_wv > 0:
        raise ValueError("Some rows have first_wv_edit_week present but has_wv_edit=False.")

    # 5. en_exists_at_creation => en_exists_by_week
    bad_en_creation = int((panel["en_exists_at_creation"] & (~panel["en_exists_by_week"])).sum())
    print(f"[5] Rows where en_exists_at_creation=True but en_exists_by_week=False: {bad_en_creation:,}")
    if bad_en_creation > 0:
        raise ValueError("Found rows where en_exists_at_creation=True but en_exists_by_week=False.")

    # 6. en_exists_by_week monotonicity within page
    # Efficient monotonicity check: once True appears, it should never return to False.
    tmp = panel[["page_id", "week", "en_exists_by_week"]].sort_values(["page_id", "week"]).copy()
    tmp["en_int"] = tmp["en_exists_by_week"].astype("int8")
    tmp["cummax_en"] = tmp.groupby("page_id")["en_int"].cummax()
    monotonic_violations = int(((tmp["cummax_en"] == 1) & (tmp["en_int"] == 0)).sum())
    print(f"[6] Monotonicity violations in en_exists_by_week: {monotonic_violations:,}")
    if monotonic_violations > 0:
        raise ValueError("en_exists_by_week is not monotonic within at least one page.")

    # 7. Nonnegative flow vars
    nonnegative_cols = [
        "pageviews_week",
        "nonbot_edits_week",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
    ]
    for col in nonnegative_cols:
        neg_count = int((panel[col] < 0).sum())
        print(f"[7] Negative values in {col}: {neg_count:,}")
        if neg_count > 0:
            raise ValueError(f"{col} contains negative values.")

    # 8. length_week_end nonnegative when present
    length_neg_count = int(panel["length_week_end"].dropna().lt(0).sum())
    print(f"[8] Negative non-null values in length_week_end: {length_neg_count:,}")
    if length_neg_count > 0:
        raise ValueError("length_week_end contains negative values.")

    # Soft summaries
    print()
    print("=== Soft summaries ===")
    print(f"Missing share of length_week_end: {(panel['length_week_end'].isna().mean()):.4%}")
    print(f"Share of zero pageviews_week:     {((panel['pageviews_week'] == 0).mean()):.4%}")
    print(f"Share of zero nonbot_edits_week:  {((panel['nonbot_edits_week'] == 0).mean()):.4%}")
    print(f"Share of zero reverts_week:       {((panel['reverts_week'] == 0).mean()):.4%}")
    print()

    print("=== Distribution summaries ===")
    print(panel[[
        "pageviews_week",
        "nonbot_edits_week",
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
    ]].describe())
    print()
    print(panel["length_week_end"].describe())
    print()
    print("All hard checks passed.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate final page-week panel for WikiVault downstream editing analysis."
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        required=True,
        help="Path to final_page_week_panel.parquet",
    )
    parser.add_argument(
        "--panel-start",
        type=str,
        default="2025-01-01",
        help="Expected panel start date (UTC). Default: 2025-01-01",
    )
    parser.add_argument(
        "--panel-end",
        type=str,
        default=None,
        help="Optional expected panel end date (UTC). If omitted, uses observed max week.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print(f"Loading panel from: {args.panel_path}")
    panel = pd.read_parquet(args.panel_path)

    run_validation_checks(
        panel=panel,
        panel_start=args.panel_start,
        panel_end=args.panel_end,
    )


if __name__ == "__main__":
    main()