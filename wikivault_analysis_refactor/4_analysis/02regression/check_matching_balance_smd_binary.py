#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


MATCHING_LAGS = 4
TOPIC_COLS = ["STEM", "Culture", "Geography", "History_and_Society"]
LAG_SOURCE_COLS = {
    "pageviews_week": "pageviews",
    "nonbot_edits_week": "any_nonbot_edit",
    "length_week_end": "length",
    "removed_bytes_week": "any_removed_bytes",
}
LOG_PREFIXES = ("pageviews", "length")


def smd(treated: pd.Series, control: pd.Series) -> float:
    treated = pd.to_numeric(treated, errors="coerce")
    control = pd.to_numeric(control, errors="coerce")

    mask = treated.notna() & control.notna()
    treated = treated[mask]
    control = control[mask]

    if len(treated) == 0:
        return np.nan

    mt = treated.mean()
    mc = control.mean()

    vt = treated.var(ddof=1)
    vc = control.var(ddof=1)

    pooled_sd = np.sqrt((vt + vc) / 2)

    if pooled_sd == 0 or pd.isna(pooled_sd):
        return np.nan

    return (mt - mc) / pooled_sd


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--matched-pairs", required=True)
    parser.add_argument("--treated-snapshot", required=True)
    parser.add_argument("--panel", required=True)
    parser.add_argument("--control-topic-features", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument("--pre-weeks", type=int, default=MATCHING_LAGS,
                        help="Number of pre-event weeks to check (default: 4)")
    args = parser.parse_args()
    if args.pre_weeks < 1:
        parser.error("--pre-weeks must be positive")

    lags = range(1, args.pre_weeks + 1)
    snapshot_lags = range(1, min(MATCHING_LAGS, args.pre_weeks) + 1)
    balance_cols = [
        f"{prefix}_lag_{lag}" for prefix in LAG_SOURCE_COLS.values() for lag in lags
    ] + TOPIC_COLS
    log_transform_cols = {
        f"{prefix}_lag_{lag}" for prefix in LOG_PREFIXES for lag in lags
    }

    matched = pd.read_parquet(args.matched_pairs)
    treated = pd.read_parquet(args.treated_snapshot)
    panel = pd.read_parquet(args.panel, columns=["page_id", "week", *LAG_SOURCE_COLS])
    control_topics = pd.read_parquet(args.control_topic_features)

    print("\n=== Loaded ===")
    print(f"matched rows: {len(matched):,}")
    print(f"treated rows: {len(treated):,}")
    print(f"panel rows: {len(panel):,}")
    print(f"control topic rows: {len(control_topics):,}")

    # ------------------------------------------------------------
    # Treated side
    # ------------------------------------------------------------

    treated_keep = ["page_id", "event_week", *TOPIC_COLS] + [
        f"{prefix}_lag_{lag}"
        for prefix in LAG_SOURCE_COLS.values()
        for lag in snapshot_lags
    ]
    missing_treated = [c for c in treated_keep if c not in treated.columns]
    if missing_treated:
        raise ValueError(f"treated snapshot missing columns: {missing_treated}")

    treated_side = treated[treated_keep].copy()
    treated_side = treated_side.rename(columns={"page_id": "treated_page_id"})

    matched["event_week"] = pd.to_datetime(matched["event_week"], utc=True)
    treated_side["event_week"] = pd.to_datetime(treated_side["event_week"], utc=True)

    matched_page_ids = pd.concat([matched["treated_page_id"], matched["control_page_id"]])
    panel = panel.loc[panel["page_id"].isin(matched_page_ids)].copy()
    panel["week"] = pd.to_datetime(panel["week"], utc=True)

    def add_panel_lags(side, id_col, panel_lags):
        for lag in panel_lags:
            lookup = side[[id_col, "event_week"]].assign(
                week=lambda rows: rows["event_week"] - pd.Timedelta(weeks=lag)
            )
            weekly = lookup.merge(
                panel.rename(columns={"page_id": id_col}),
                on=[id_col, "week"],
                how="left",
                validate="m:1",
                indicator=True,
            )
            for source, prefix in LAG_SOURCE_COLS.items():
                values = weekly[source]
                if prefix.startswith("any_"):
                    values = values.gt(0).where(weekly["_merge"].eq("both"))
                side[f"{prefix}_lag_{lag}"] = values.to_numpy()
        return side

    treated_side = add_panel_lags(
        treated_side, "treated_page_id", range(MATCHING_LAGS + 1, args.pre_weeks + 1)
    )
    control_side = matched[["control_page_id", "event_week"]].drop_duplicates()
    control_side = add_panel_lags(control_side, "control_page_id", lags)
    control_side = control_side.merge(
        control_topics[["page_id", *TOPIC_COLS]]
        .drop_duplicates("page_id")
        .rename(columns={"page_id": "control_page_id"}),
        on="control_page_id",
        how="left",
        validate="m:1",
    )

    # ------------------------------------------------------------
    # Merge treated/control features onto matched pairs
    # ------------------------------------------------------------

    balance_df = matched[
        ["treated_page_id", "control_page_id", "event_week"]
    ].copy()

    balance_df = balance_df.merge(
        treated_side,
        on=["treated_page_id", "event_week"],
        how="left",
        validate="m:1",
    )

    # Rename treated features before adding controls.
    balance_df = balance_df.rename(
        columns={
            c: f"{c}_treated"
            for c in balance_cols
            if c in balance_df.columns
        }
    )

    control_side = control_side.rename(
        columns={
            c: f"{c}_control"
            for c in balance_cols
            if c in control_side.columns
        }
    )

    balance_df = balance_df.merge(
        control_side,
        on=["control_page_id", "event_week"],
        how="left",
        validate="m:1",
    )

    # ------------------------------------------------------------
    # Compute raw and log1p SMD
    # ------------------------------------------------------------

    rows = []

    for col in balance_cols:
        tcol = f"{col}_treated"
        ccol = f"{col}_control"

        if tcol not in balance_df.columns or ccol not in balance_df.columns:
            rows.append(
                {
                    "feature": col,

                    "raw_smd": np.nan,
                    "raw_abs_smd": np.nan,

                    "log1p_smd": np.nan,
                    "log1p_abs_smd": np.nan,

                    "treated_mean": np.nan,
                    "control_mean": np.nan,
                    "treated_median": np.nan,
                    "control_median": np.nan,

                    "treated_log1p_mean": np.nan,
                    "control_log1p_mean": np.nan,

                    "n_pairs_used": 0,
                    "note": "missing columns",
                }
            )
            continue

        t = pd.to_numeric(balance_df[tcol], errors="coerce")
        c = pd.to_numeric(balance_df[ccol], errors="coerce")

        mask = t.notna() & c.notna()
        t_valid = t[mask]
        c_valid = c[mask]

        # -------------------------
        # Raw-scale balance
        # -------------------------

        raw_smd = smd(t_valid, c_valid)

        # -------------------------
        # Matching-scale balance
        # -------------------------

        if col in log_transform_cols:
            t_log = pd.Series(
                np.log1p(np.clip(t_valid.to_numpy(dtype=float), a_min=0, a_max=None)),
                index=t_valid.index,
            )

            c_log = pd.Series(
                np.log1p(np.clip(c_valid.to_numpy(dtype=float), a_min=0, a_max=None)),
                index=c_valid.index,
            )

            log1p_smd = smd(t_log, c_log)

            treated_log1p_mean = t_log.mean()
            control_log1p_mean = c_log.mean()

        else:
            log1p_smd = np.nan
            treated_log1p_mean = np.nan
            control_log1p_mean = np.nan

        rows.append(
            {
                "feature": col,

                "raw_smd": raw_smd,
                "raw_abs_smd": abs(raw_smd) if pd.notna(raw_smd) else np.nan,

                "log1p_smd": log1p_smd,
                "log1p_abs_smd": (
                    abs(log1p_smd) if pd.notna(log1p_smd) else np.nan
                ),

                "treated_mean": t_valid.mean(),
                "control_mean": c_valid.mean(),
                "treated_median": t_valid.median(),
                "control_median": c_valid.median(),

                "treated_log1p_mean": treated_log1p_mean,
                "control_log1p_mean": control_log1p_mean,

                "n_pairs_used": int(mask.sum()),
                "note": "",
            }
        )

    smd_df = pd.DataFrame(rows)

    # Behavioral variables were matched on log1p scale, so use that
    # as the primary balance diagnostic where available.
    smd_df["matching_scale_abs_smd"] = np.where(
        smd_df["log1p_abs_smd"].notna(),
        smd_df["log1p_abs_smd"],
        smd_df["raw_abs_smd"],
    )

    smd_df = smd_df.sort_values(
        "matching_scale_abs_smd",
        ascending=False,
        na_position="last",
    )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    smd_df.to_csv(output, index=False)

    print("\n=== SMD summary ===")
    print(smd_df.to_string(index=False))

    print("\n=== Rule of thumb ===")
    print("abs(SMD) < 0.10: good balance")
    print("abs(SMD) < 0.25: often acceptable, but inspect")
    print(
    "For pageviews and length, log1p SMD corresponds to the scale used for matching."
    )
    print(
        "For binary editing/removal indicators and topic scores, "
        "raw SMD corresponds to the scale used for matching."
    )


if __name__ == "__main__":
    main()