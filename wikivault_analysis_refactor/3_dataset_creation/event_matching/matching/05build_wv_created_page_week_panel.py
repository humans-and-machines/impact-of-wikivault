#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


COUNT_OUTCOME_COLS = [
    "pageviews_week",
    "nonbot_edits_week",
    "added_bytes_week",
    "removed_bytes_week",
    "reverts_week",
]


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


def require_columns(df: pd.DataFrame, required: list[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} missing columns: {missing}")


def to_week_start_monday(s: pd.Series) -> pd.Series:
    dt = pd.to_datetime(s, utc=True, errors="coerce")
    return (dt - pd.to_timedelta(dt.dt.weekday, unit="D")).dt.normalize()


def build_page_info(matched: pd.DataFrame) -> pd.DataFrame:
    require_columns(
        matched,
        ["pair_id", "treated_page_id", "control_page_id", "created_week"],
        "matched",
    )

    treated = matched[
        ["pair_id", "treated_page_id", "created_week"]
    ].rename(columns={"treated_page_id": "page_id"})
    treated["treated"] = 1
    treated["role"] = "treated"

    control = matched[
        ["pair_id", "control_page_id", "created_week"]
    ].rename(columns={"control_page_id": "page_id"})
    control["treated"] = 0
    control["role"] = "control"

    page_info = pd.concat([treated, control], ignore_index=True)

    page_info["created_week"] = to_week_start_monday(page_info["created_week"])

    if page_info["page_id"].duplicated().any():
        dupes = page_info.loc[
            page_info["page_id"].duplicated(keep=False),
            "page_id",
        ].unique()
        raise ValueError(f"Duplicate page_ids in matched pairs: {dupes[:10]}")

    return page_info


def aggregate_pageviews(pageviews: pd.DataFrame, page_ids: set[int]) -> pd.DataFrame:
    require_columns(pageviews, ["day", "page_id", "views_total"], "pageviews")

    df = pageviews.loc[pageviews["page_id"].isin(page_ids)].copy()
    df["week"] = to_week_start_monday(df["day"])

    return (
        df.groupby(["page_id", "week"], as_index=False)
        .agg(pageviews_week=("views_total", "sum"))
    )


def aggregate_edits(edits: pd.DataFrame, page_ids: set[int]) -> pd.DataFrame:
    require_columns(
        edits,
        [
            "page_id",
            "timestamp",
            "is_bot",
            "user_type",
            "delta_bytes",
            "text_len",
        ],
        "edits",
    )

    df = edits.loc[edits["page_id"].isin(page_ids)].copy()
    df["week"] = to_week_start_monday(df["timestamp"])

    nonbot = df.loc[
        (~df["is_bot"].fillna(False).astype(bool))
        & (df["user_type"] != 1)
    ].copy()

    nonbot["added_bytes"] = nonbot["delta_bytes"].clip(lower=0)
    nonbot["removed_bytes"] = -nonbot["delta_bytes"].clip(upper=0)

    if "comment" in nonbot.columns:
        comment = nonbot["comment"].fillna("").astype(str).str.lower()
        nonbot["is_revert"] = (
            comment.str.contains("revert")
            | comment.str.contains("rv")
            | comment.str.contains("되돌")
        )
    else:
        nonbot["is_revert"] = False

    weekly_counts = (
        nonbot.groupby(["page_id", "week"], as_index=False)
        .agg(
            nonbot_edits_week=("page_id", "size"),
            added_bytes_week=("added_bytes", "sum"),
            removed_bytes_week=("removed_bytes", "sum"),
            reverts_week=("is_revert", "sum"),
        )
    )

    length_week = (
        df.sort_values(["page_id", "week", "timestamp"])
        .groupby(["page_id", "week"], as_index=False)
        .agg(length_week_end=("text_len", "last"))
    )

    return weekly_counts.merge(
        length_week,
        on=["page_id", "week"],
        how="outer",
    )


def compute_max_observed_week(
    pageviews: pd.DataFrame,
    edits: pd.DataFrame,
) -> pd.Timestamp:
    require_columns(pageviews, ["day"], "pageviews")
    require_columns(edits, ["timestamp"], "edits")

    pv_week_max = to_week_start_monday(pageviews["day"]).max()
    edit_week_max = to_week_start_monday(edits["timestamp"]).max()

    max_observed_week = max(pv_week_max, edit_week_max)

    if pd.isna(max_observed_week):
        raise ValueError("Could not compute max_observed_week.")

    return max_observed_week


def build_week_grid(
    page_info: pd.DataFrame,
    min_week_offset: int,
    max_week_offset: int,
    max_observed_week: pd.Timestamp,
) -> pd.DataFrame:
    rows = []

    max_observed_week = pd.Timestamp(max_observed_week)
    if max_observed_week.tz is None:
        max_observed_week = max_observed_week.tz_localize("UTC")
    else:
        max_observed_week = max_observed_week.tz_convert("UTC")

    for row in page_info.itertuples(index=False):
        for k in range(min_week_offset, max_week_offset + 1):
            target_week = row.created_week + pd.Timedelta(weeks=k)

            if target_week > max_observed_week:
                continue

            rows.append(
                {
                    "pair_id": row.pair_id,
                    "page_id": row.page_id,
                    "treated": row.treated,
                    "role": row.role,
                    "created_week": row.created_week,
                    "weeks_since_creation": k,
                    "week": target_week,
                }
            )

    return pd.DataFrame(rows)


def forward_fill_length(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()

    panel = panel.sort_values(["page_id", "week"]).reset_index(drop=True)

    panel["length_week_end_observed"] = panel["length_week_end"]

    panel["length_week_end"] = (
        panel.groupby("page_id")["length_week_end"]
        .ffill()
    )

    panel["length_week_end"] = (
        panel.groupby("page_id")["length_week_end"]
        .bfill()
    )

    return panel


def add_length_deltas(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()

    baseline = (
        panel.loc[
            panel["weeks_since_creation"] == 0,
            ["pair_id", "treated", "length_week_end"],
        ]
        .rename(columns={"length_week_end": "length_creation_week"})
    )

    panel = panel.merge(
        baseline,
        on=["pair_id", "treated"],
        how="left",
        validate="m:1",
    )

    panel["cum_delta_length_from_creation"] = (
        panel["length_week_end"] - panel["length_creation_week"]
    )

    final_horizon = (
        panel.loc[
            panel["weeks_since_creation"] == 4,
            ["pair_id", "treated", "length_week_end"],
        ]
        .rename(columns={"length_week_end": "length_post4"})
    )

    panel = panel.merge(
        final_horizon,
        on=["pair_id", "treated"],
        how="left",
        validate="m:1",
    )

    panel["delta_length_post4_from_creation"] = (
        panel["length_post4"] - panel["length_creation_week"]
    )

    return panel


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--matched-pairs-path", type=Path, required=True)
    parser.add_argument("--pageviews-path", type=Path, required=True)
    parser.add_argument("--edits-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)

    parser.add_argument("--min-week-offset", type=int, default=0)
    parser.add_argument("--max-week-offset", type=int, default=12)

    args = parser.parse_args()
    setup_logger(args.log_path)

    logging.info("Loading matched pairs: %s", args.matched_pairs_path)
    matched = pd.read_parquet(args.matched_pairs_path)

    logging.info("Loading pageviews: %s", args.pageviews_path)
    pageviews = pd.read_parquet(args.pageviews_path)

    logging.info("Loading edits: %s", args.edits_path)
    edits = pd.read_parquet(args.edits_path)

    page_info = build_page_info(matched)
    page_ids = set(page_info["page_id"].astype(int))

    logging.info("matched pairs: %s", f"{matched['pair_id'].nunique():,}")
    logging.info("unique pages in panel: %s", f"{len(page_ids):,}")

    max_observed_week = compute_max_observed_week(
        pageviews=pageviews,
        edits=edits,
    )

    logging.info("max observed week: %s", max_observed_week)

    grid = build_week_grid(
        page_info=page_info,
        min_week_offset=args.min_week_offset,
        max_week_offset=args.max_week_offset,
        max_observed_week=max_observed_week,
    )

    logging.info("grid rows: %s", f"{len(grid):,}")
    logging.info("grid week min/max: %s / %s", grid["week"].min(), grid["week"].max())

    pv_week = aggregate_pageviews(pageviews, page_ids)
    edit_week = aggregate_edits(edits, page_ids)

    logging.info("pageview weekly rows: %s", f"{len(pv_week):,}")
    logging.info("edit weekly rows: %s", f"{len(edit_week):,}")
    logging.info("edit_week week min/max: %s / %s", edit_week["week"].min(), edit_week["week"].max())

    logging.info(
        "grid sample weeks:\n%s",
        grid["week"].drop_duplicates().sort_values().head(10).to_string(index=False),
    )

    logging.info(
        "edit sample weeks:\n%s",
        edit_week["week"].drop_duplicates().sort_values().head(10).to_string(index=False),
    )

    panel = grid.merge(
        pv_week,
        on=["page_id", "week"],
        how="left",
        validate="m:1",
    )

    panel = panel.merge(
        edit_week,
        on=["page_id", "week"],
        how="left",
        validate="m:1",
    )

    for col in COUNT_OUTCOME_COLS:
        panel[col] = panel[col].fillna(0)

    panel = forward_fill_length(panel)
    panel = add_length_deltas(panel)

    panel = panel.sort_values(
        ["pair_id", "treated", "page_id", "weeks_since_creation"]
    ).reset_index(drop=True)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(args.output_path, index=False)

    logging.info("Saved panel to: %s", args.output_path)
    logging.info("panel shape: %s x %s", f"{len(panel):,}", panel.shape[1])
    logging.info("columns: %s", list(panel.columns))

    logging.info(
        "weeks_since_creation distribution:\n%s",
        panel["weeks_since_creation"]
        .value_counts()
        .sort_index()
        .to_string(),
    )

    logging.info(
        "missing length_week_end_observed share: %.4f",
        panel["length_week_end_observed"].isna().mean(),
    )

    logging.info(
        "missing length_week_end after ffill/bfill share: %.4f",
        panel["length_week_end"].isna().mean(),
    )

    if 4 in set(panel["weeks_since_creation"]):
        logging.info(
            "pairs with week 4 observed by role:\n%s",
            panel.loc[panel["weeks_since_creation"] == 4]
            .groupby("role")["pair_id"]
            .nunique()
            .to_string(),
        )

    logging.info("Done.")


if __name__ == "__main__":
    main()