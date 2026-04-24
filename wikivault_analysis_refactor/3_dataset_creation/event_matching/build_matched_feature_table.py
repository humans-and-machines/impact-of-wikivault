#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd


FEATURE_COLS = [
    "pageviews_lag_1",
    "pre4_pageviews_mean",
    "nonbot_edits_lag_1",
    "pre4_nonbot_edits_sum",
    "length_lag_1",
    "pre4_added_bytes_sum",
    "pre4_removed_bytes_sum",
    "pre4_reverts_sum",
    "pre4_length_last",
]


def setup_logger(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_path), logging.StreamHandler()],
        force=True,
    )


def build_control_snapshot_pre4_for_anchor_week(
    panel: pd.DataFrame,
    anchor_week: pd.Timestamp,
    require_full_pre4: bool = True,
) -> pd.DataFrame:
    anchor_week = pd.Timestamp(anchor_week)
    if anchor_week.tz is None:
        anchor_week = anchor_week.tz_localize("UTC")
    else:
        anchor_week = anchor_week.tz_convert("UTC")

    df = panel.loc[panel["has_wv_edit"] == False].copy()
    df["week"] = pd.to_datetime(df["week"], utc=True, errors="coerce")

    alive_ids = df.loc[df["week"] == anchor_week, "page_id"].unique()
    df = df.loc[df["page_id"].isin(alive_ids)].copy()

    df["rel_week"] = ((df["week"] - anchor_week).dt.days // 7).astype("Int64")
    pre = df.loc[df["rel_week"].between(-4, -1, inclusive="both")].copy()

    if pre.empty:
        return pd.DataFrame()

    support = (
        pre.groupby("page_id", as_index=False)
        .agg(
            event_week=("week", lambda s: anchor_week),
            created_month=("created_month", "first"),
            en_exists_at_creation=("en_exists_at_creation", "first"),
            pre_weeks_observed=("week", "nunique"),
        )
    )
    support["has_full_pre4"] = support["pre_weeks_observed"].eq(4)

    lag1 = pre.loc[pre["rel_week"] == -1, [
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

    snap = support.merge(lag1, on="page_id", how="left")
    snap = snap.merge(pre4, on="page_id", how="left")

    if require_full_pre4:
        snap = snap.loc[snap["has_full_pre4"]].copy()

    return snap


def process_one_event_week(args_tuple):
    event_week, matched_g, panel = args_tuple

    control_snap = build_control_snapshot_pre4_for_anchor_week(
        panel=panel,
        anchor_week=event_week,
        require_full_pre4=True,
    )

    needed = matched_g[["control_page_id", "event_week"]].copy()
    control_snap = control_snap.rename(columns={"page_id": "control_page_id"})

    out = needed.merge(
        control_snap,
        on=["control_page_id", "event_week"],
        how="left",
    )

    return out


def compute_smd(t, c):
    t = pd.to_numeric(t, errors="coerce")
    c = pd.to_numeric(c, errors="coerce")

    mt, mc = t.mean(), c.mean()
    vt, vc = t.var(ddof=1), c.var(ddof=1)
    pooled = ((vt + vc) / 2) ** 0.5

    if pd.isna(pooled) or pooled == 0:
        return 0.0 if mt == mc else float("inf")

    return (mt - mc) / pooled


def build_matched_feature_table(
    matched_pairs: pd.DataFrame,
    treated_snapshot: pd.DataFrame,
    panel: pd.DataFrame,
    n_jobs: int,
) -> pd.DataFrame:
    matched = matched_pairs.copy()
    matched["event_week"] = pd.to_datetime(matched["event_week"], utc=True)

    treated_cols = ["page_id", "event_week"] + FEATURE_COLS
    treated = treated_snapshot[treated_cols].copy()
    treated = treated.rename(columns={"page_id": "treated_page_id"})
    treated["event_week"] = pd.to_datetime(treated["event_week"], utc=True)

    matched_t = matched.merge(
        treated,
        on=["treated_page_id", "event_week"],
        how="left",
    )

    for col in FEATURE_COLS:
        matched_t = matched_t.rename(columns={col: f"treated_{col}"})

    groups = [
        (event_week, g.copy(), panel)
        for event_week, g in matched.groupby("event_week")
    ]

    logging.info("Building matched control features for %d event weeks", len(groups))

    if n_jobs <= 1:
        control_parts = [process_one_event_week(x) for x in groups]
    else:
        control_parts = []
        with ProcessPoolExecutor(max_workers=n_jobs) as ex:
            futures = [ex.submit(process_one_event_week, x) for x in groups]
            for fut in as_completed(futures):
                control_parts.append(fut.result())

    controls = pd.concat(control_parts, ignore_index=True)

    control_keep = ["control_page_id", "event_week"] + FEATURE_COLS
    controls = controls[control_keep].copy()

    for col in FEATURE_COLS:
        controls = controls.rename(columns={col: f"control_{col}"})

    out = matched_t.merge(
        controls,
        on=["control_page_id", "event_week"],
        how="left",
    )

    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--matched-pairs-path", type=Path, required=True)
    p.add_argument("--treated-snapshot-path", type=Path, required=True)
    p.add_argument("--panel-path", type=Path, required=True)
    p.add_argument("--output-path", type=Path, required=True)
    p.add_argument("--log-path", type=Path, required=True)
    p.add_argument("--n-jobs", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    setup_logger(args.log_path)

    logging.info("Loading matched_pairs: %s", args.matched_pairs_path)
    matched_pairs = pd.read_parquet(args.matched_pairs_path)

    logging.info("Loading treated_snapshot: %s", args.treated_snapshot_path)
    treated_snapshot = pd.read_parquet(args.treated_snapshot_path)

    logging.info("Loading panel: %s", args.panel_path)
    panel = pd.read_parquet(args.panel_path)

    logging.info("matched_pairs shape: %s", matched_pairs.shape)
    logging.info("treated_snapshot shape: %s", treated_snapshot.shape)
    logging.info("panel shape: %s", panel.shape)

    out = build_matched_feature_table(
        matched_pairs=matched_pairs,
        treated_snapshot=treated_snapshot,
        panel=panel,
        n_jobs=args.n_jobs,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output_path, index=False)

    logging.info("Saved matched feature table: %s", args.output_path)
    logging.info("shape: %s", out.shape)

    missing_controls = out[[f"control_{c}" for c in FEATURE_COLS]].isna().any(axis=1).sum()
    logging.info("Rows with any missing control feature: %s", f"{missing_controls:,}")


if __name__ == "__main__":
    main()