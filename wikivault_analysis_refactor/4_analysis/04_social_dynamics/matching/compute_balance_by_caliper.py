#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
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


def compute_smd(t, c):
    t = pd.to_numeric(t, errors="coerce")
    c = pd.to_numeric(c, errors="coerce")

    mt, mc = t.mean(), c.mean()
    vt, vc = t.var(ddof=1), c.var(ddof=1)
    pooled = np.sqrt((vt + vc) / 2)

    if pd.isna(pooled) or pooled == 0:
        return 0.0 if mt == mc else np.inf

    return (mt - mc) / pooled


def make_balance_table(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []

    for col in cols:
        tcol = f"treated_{col}"
        ccol = f"control_{col}"

        smd = compute_smd(df[tcol], df[ccol])

        rows.append({
            "feature": col,
            "treated_mean": pd.to_numeric(df[tcol], errors="coerce").mean(),
            "control_mean": pd.to_numeric(df[ccol], errors="coerce").mean(),
            "smd": smd,
            "abs_smd": abs(smd) if pd.notna(smd) else np.nan,
        })

    return pd.DataFrame(rows).sort_values("abs_smd", ascending=False)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--matched-feature-table-path", type=Path, required=True)
    p.add_argument("--output-summary-path", type=Path, required=True)
    p.add_argument("--output-detail-dir", type=Path, required=True)
    return p.parse_args()


def main():
    args = parse_args()

    df = pd.read_parquet(args.matched_feature_table_path)

    q = df["distance"].quantile([0.90, 0.95])

    candidate_calipers = {
        "no_caliper": np.inf,
        "c0.5": 0.5,
        "c0.75": 0.75,
        "c1.0": 1.0,
        "c1.5": 1.5,
        "c2.0": 2.0,
        "q90": float(q.loc[0.90]),
        "q95": float(q.loc[0.95]),
    }

    args.output_detail_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    total = len(df)

    for name, cal in candidate_calipers.items():
        if np.isinf(cal):
            sub = df.copy()
        else:
            sub = df.loc[df["distance"] <= cal].copy()

        bal = make_balance_table(sub, FEATURE_COLS)

        detail_path = args.output_detail_dir / f"balance_{name}.csv"
        bal.to_csv(detail_path, index=False)

        rows.append({
            "caliper_name": name,
            "caliper_value": cal,
            "n_matches": len(sub),
            "drop_rate": 1 - len(sub) / total,
            "max_abs_smd": bal["abs_smd"].max(),
            "mean_abs_smd": bal["abs_smd"].mean(),
            "detail_path": str(detail_path),
        })

    summary = pd.DataFrame(rows).sort_values(["max_abs_smd", "drop_rate"])
    args.output_summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_summary_path, index=False)

    print(summary)


if __name__ == "__main__":
    main()