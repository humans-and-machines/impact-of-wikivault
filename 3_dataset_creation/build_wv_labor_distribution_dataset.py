#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build page-level dataset for WV labor distribution analysis.

Design
------
Unit:
- one row per page

Sample restriction:
- namespace 0
- non-redirect
- valid page creation timestamp
- page creator must be logged-in

Treatment / Control:
- treated: WV-created page
- control: never-WV-touched page

Windows:
- 3, 7, 14, 30, 60, 90 days
- day 0 included

Main outcome logic:
- "subsequent edits" exclude bots
- two versions:
    1) include all human edits
    2) exclude creator-consecutive human edits
- creator-consecutive means:
    starting from page creation, consecutive edits by the creator until the first
    non-creator edit appears; after that point creator edits are counted normally.

Features:
- created_month
- initial_len_bytes
- initial_len_text
- translation_available:
    1 if en_page_creation_timestamp < page_created_timestamp, else 0

Output:
- page-level wide dataset

Usage:
python build_wv_labor_distribution_dataset.py \
    --pages-path data/canonical/page_attributes.parquet \
    --revisions-path data/canonical/revisions.parquet \
    --output-path data/analysis/wv_labor_distribution/page_level_wide.parquet
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


WINDOWS = [3, 7, 14, 30, 60, 90]
TEMP_ACCOUNT_PATTERN = re.compile(r"^~20\d{2}-")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages-path", type=Path, required=True)
    parser.add_argument("--revisions-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def to_datetime_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def assign_series_by_page(results: pd.DataFrame, colname: str, series: pd.Series, fill_value=0) -> None:
    aligned = results["page_id"].map(series)
    if fill_value is not None:
        aligned = aligned.fillna(fill_value)
    results[colname] = aligned


def build_dataset(pages: pd.DataFrame, revs: pd.DataFrame) -> pd.DataFrame:
    # ========================================================
    # 1) Prepare pages
    # ========================================================
    pages = pages.copy()

    required_page_cols = [
        "page_id",
        "page_namespace",
        "page_is_redirect",
        "wv_edited",
        "page_created_timestamp",
        "initial_wv_edit_timestamp",
        "en_page_creation_timestamp",
    ]
    missing_page_cols = [c for c in required_page_cols if c not in pages.columns]
    if missing_page_cols:
        raise ValueError(f"Missing required page columns: {missing_page_cols}")

    pages["page_created_timestamp"] = to_datetime_utc(pages["page_created_timestamp"])
    pages["initial_wv_edit_timestamp"] = to_datetime_utc(pages["initial_wv_edit_timestamp"])
    pages["en_page_creation_timestamp"] = to_datetime_utc(pages["en_page_creation_timestamp"])

    pages = pages.loc[
        (pages["page_namespace"] == 0)
        & (pages["page_is_redirect"] == False)
        & (pages["page_created_timestamp"].notna())
    ].copy()

    pages["is_wv_created"] = (
        pages["initial_wv_edit_timestamp"].notna()
        & (pages["initial_wv_edit_timestamp"] == pages["page_created_timestamp"])
    )

    pages["never_wv"] = ~pages["wv_edited"].fillna(False).astype(bool)

    pages = pages.loc[pages["is_wv_created"] | pages["never_wv"]].copy()

    pages["translation_available"] = (
        pages["en_page_creation_timestamp"].notna()
        & (pages["en_page_creation_timestamp"] < pages["page_created_timestamp"])
    ).astype(int)

    pages["created_month"] = pages["page_created_timestamp"].dt.to_period("M").astype(str)

    # ========================================================
    # 2) Prepare revisions
    # ========================================================
    revs = revs.copy()

    required_rev_cols = [
        "page_id",
        "timestamp",
        "user_id",
        "user_text",
        "bytes",
        "text_len",
        "delta_bytes",
        "is_bot",
    ]
    missing_rev_cols = [c for c in required_rev_cols if c not in revs.columns]
    if missing_rev_cols:
        raise ValueError(f"Missing required revision columns: {missing_rev_cols}")

    revs["timestamp"] = to_datetime_utc(revs["timestamp"])
    revs = revs.loc[revs["timestamp"].notna()].copy()

    # Join page creation timestamp and keep only pages in analysis sample
    revs = revs.merge(
        pages[["page_id", "page_created_timestamp"]],
        on="page_id",
        how="inner",
        validate="many_to_one",
    )

    revs["delta_days"] = (
        (revs["timestamp"] - revs["page_created_timestamp"]).dt.total_seconds() / 86400.0
    )

    # include day 0 and later only
    revs = revs.loc[revs["delta_days"] >= 0].copy()

    sort_cols = ["page_id", "timestamp"]
    if "rev_id" in revs.columns:
        sort_cols.append("rev_id")
    revs = revs.sort_values(sort_cols).reset_index(drop=True)

    revs["user_id_numeric"] = pd.to_numeric(revs["user_id"], errors="coerce")
    revs["is_bot"] = revs["is_bot"].fillna(False).astype(bool)

    # anon definition for edit-composition metrics
    revs["user_text_str"] = revs["user_text"].astype("string")
    revs["is_temp_account"] = revs["user_text_str"].fillna("").str.match(TEMP_ACCOUNT_PATTERN)
    revs["is_anon"] = (
        revs["user_id_numeric"].isna()
        | (revs["user_id_numeric"] == 0)
        | revs["is_temp_account"]
    )
    revs["is_loggedin"] = ~revs["is_anon"]

    revs["is_pos"] = revs["delta_bytes"] > 0
    revs["is_nonpos"] = revs["delta_bytes"] <= 0

    # ========================================================
    # 3) Identify creation revision and keep logged-in creators only
    # ========================================================
    creation_revs = revs.groupby("page_id", as_index=False).first().copy()

    creation_revs["creator_user_id"] = creation_revs["user_id_numeric"]
    creation_revs["creator_is_loggedin"] = (
        creation_revs["creator_user_id"].notna()
        & (creation_revs["creator_user_id"] != 0)
    )

    loggedin_page_ids = set(
        creation_revs.loc[creation_revs["creator_is_loggedin"], "page_id"].tolist()
    )

    # Restrict both pages/results and revs to logged-in-created pages only
    pages = pages.loc[pages["page_id"].isin(loggedin_page_ids)].copy()
    revs = revs.loc[revs["page_id"].isin(loggedin_page_ids)].copy()
    creation_revs = creation_revs.loc[creation_revs["page_id"].isin(loggedin_page_ids)].copy()

    results = pages[
        [
            "page_id",
            "page_created_timestamp",
            "created_month",
            "is_wv_created",
            "never_wv",
            "translation_available",
        ]
    ].copy()

    creator_map = creation_revs[["page_id", "creator_user_id"]].copy()
    results = results.merge(creator_map, on="page_id", how="left", validate="one_to_one")
    revs = revs.merge(creator_map, on="page_id", how="left", validate="many_to_one")

    # initial length features from creation revision
    init_len = creation_revs[["page_id", "bytes", "text_len"]].rename(
        columns={
            "bytes": "initial_len_bytes",
            "text_len": "initial_len_text",
        }
    )
    results = results.merge(init_len, on="page_id", how="left", validate="one_to_one")

    # ========================================================
    # 4) Creator-consecutive edits (logged-in creator only)
    # ========================================================
    revs["is_creator"] = revs["user_id_numeric"] == revs["creator_user_id"]

    revs["noncreator_seen_cum"] = (
        (~revs["is_creator"])
        .groupby(revs["page_id"])
        .cumsum()
    )

    revs["is_creator_consecutive"] = revs["is_creator"] & (revs["noncreator_seen_cum"] == 0)

    # ========================================================
    # 5) Windowed aggregations
    # ========================================================
    max_obs_ts = revs["timestamp"].max()

    for w in WINDOWS:
        results[f"eligible_{w}d"] = (
            (max_obs_ts - results["page_created_timestamp"]).dt.total_seconds() / 86400.0 >= w
        ).astype(int)

        df_w = revs.loc[revs["delta_days"] <= w].copy()

        # human-only subset for main subsequent-edit metrics
        df_human = df_w.loc[~df_w["is_bot"]].copy()
        df_human_nocseq = df_human.loc[~df_human["is_creator_consecutive"]].copy()

        # subsequent edits (human only)
        s_edits_all = df_human.groupby("page_id").size()
        s_edits_nocseq = df_human_nocseq.groupby("page_id").size()

        assign_series_by_page(results, f"edits_all_{w}d", s_edits_all, fill_value=0)
        assign_series_by_page(results, f"edits_nocreatorseq_{w}d", s_edits_nocseq, fill_value=0)

        # positive / non-positive edit counts (human only)
        s_pos_edits = df_human.groupby("page_id")["is_pos"].sum()
        s_nonpos_edits = df_human.groupby("page_id")["is_nonpos"].sum()

        assign_series_by_page(results, f"pos_edits_{w}d", s_pos_edits, fill_value=0)
        assign_series_by_page(results, f"nonpos_edits_{w}d", s_nonpos_edits, fill_value=0)

        # byte sums (human only)
        s_pos_bytes = (
            df_human.loc[df_human["is_pos"]]
            .groupby("page_id")["delta_bytes"]
            .sum()
        )

        s_deleted_bytes = (
            df_human.loc[df_human["is_nonpos"]]
            .assign(deleted_bytes=lambda x: -x["delta_bytes"].clip(upper=0))
            .groupby("page_id")["deleted_bytes"]
            .sum()
        )

        assign_series_by_page(results, f"pos_bytes_{w}d", s_pos_bytes, fill_value=0)
        assign_series_by_page(results, f"deleted_bytes_{w}d", s_deleted_bytes, fill_value=0)

        # bot edit proportion: denominator = all edits in window
        s_bot = df_w.groupby("page_id")["is_bot"].sum()
        s_total = df_w.groupby("page_id").size()
        s_bot_prop = (s_bot / s_total).replace([np.inf, -np.inf], np.nan)

        assign_series_by_page(results, f"bot_edit_prop_{w}d", s_bot_prop, fill_value=0.0)

        # human edit composition: denominator = human edits only
        s_anon_human = df_human.groupby("page_id")["is_anon"].sum()
        s_logged_human = df_human.groupby("page_id")["is_loggedin"].sum()
        s_total_human = df_human.groupby("page_id").size()

        s_anon_prop = (s_anon_human / s_total_human).replace([np.inf, -np.inf], np.nan)
        s_logged_prop = (s_logged_human / s_total_human).replace([np.inf, -np.inf], np.nan)

        assign_series_by_page(results, f"anon_edit_prop_{w}d", s_anon_prop, fill_value=0.0)
        assign_series_by_page(results, f"loggedin_edit_prop_{w}d", s_logged_prop, fill_value=0.0)

        # unique logged-in contributors (human only)
        s_unique_logged = (
            df_human.loc[df_human["is_loggedin"]]
            .groupby("page_id")["user_id_numeric"]
            .nunique()
        )

        assign_series_by_page(
            results,
            f"unique_loggedin_contributors_{w}d",
            s_unique_logged,
            fill_value=0,
        )

    # ========================================================
    # 6) Final typing / cleanup
    # ========================================================
    int_prefixes = (
        "eligible_",
        "edits_all_",
        "edits_nocreatorseq_",
        "pos_edits_",
        "nonpos_edits_",
        "pos_bytes_",
        "deleted_bytes_",
        "unique_loggedin_contributors_",
    )
    for col in results.columns:
        if col.startswith(int_prefixes):
            results[col] = pd.to_numeric(results[col], errors="coerce").fillna(0).astype("int64")

    float_prefixes = (
        "bot_edit_prop_",
        "anon_edit_prop_",
        "loggedin_edit_prop_",
    )
    for col in results.columns:
        if col.startswith(float_prefixes):
            results[col] = pd.to_numeric(results[col], errors="coerce").fillna(0.0).astype("float64")

    results["is_wv_created"] = results["is_wv_created"].astype(int)
    results["never_wv"] = results["never_wv"].astype(int)
    results["translation_available"] = results["translation_available"].astype(int)

    results["creator_user_id"] = pd.to_numeric(results["creator_user_id"], errors="coerce").astype("Int64")
    results["initial_len_bytes"] = pd.to_numeric(results["initial_len_bytes"], errors="coerce")
    results["initial_len_text"] = pd.to_numeric(results["initial_len_text"], errors="coerce")

    return results


def main() -> None:
    args = parse_args()

    print("Loading pages...")
    pages = pd.read_parquet(args.pages_path)

    print("Loading revisions...")
    revs = pd.read_parquet(args.revisions_path)

    print("Building dataset...")
    out = build_dataset(pages, revs)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output_path, index=False)

    print(f"Saved to: {args.output_path}")
    print(f"Shape: {out.shape}")

    print("\nTreatment counts:")
    print(out["is_wv_created"].value_counts(dropna=False).sort_index())

    elig_cols = [f"eligible_{w}d" for w in WINDOWS]
    print("\nEligibility rates:")
    print(out[elig_cols].mean().round(4))

    print("\nInitial length summary:")
    print(out[["initial_len_bytes", "initial_len_text"]].describe().round(2))


if __name__ == "__main__":
    main()