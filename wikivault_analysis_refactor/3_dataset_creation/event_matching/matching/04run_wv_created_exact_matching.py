#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


MATCH_COLS = [
    "created_week",
    "top_macro_topic",
    "en_exists_at_creation",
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


def require_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} missing columns: {missing}")


def add_created_week(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if "created_week" not in df.columns:
        df["page_created_timestamp"] = pd.to_datetime(
            df["page_created_timestamp"],
            utc=True,
            errors="coerce",
        )

        df["created_week"] = (
            df["page_created_timestamp"]
            .dt.to_period("W-MON")
            .dt.start_time
            .dt.date
        )

    return df


def exact_match(
    treated: pd.DataFrame,
    control: pd.DataFrame,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    treated = add_created_week(treated)
    control = add_created_week(control)

    require_columns(treated, ["page_id", "page_title"] + MATCH_COLS, "treated")
    require_columns(control, ["page_id", "page_title"] + MATCH_COLS, "control")

    treated = treated.dropna(subset=MATCH_COLS).copy()
    control = control.dropna(subset=MATCH_COLS).copy()

    control = control.loc[
        ~control["page_id"].isin(treated["page_id"])
    ].copy()

    rng = pd.Series(control.index).sample(
        frac=1,
        random_state=random_state,
    ).tolist()

    control = control.loc[rng].copy()

    used_controls = set()
    matched_rows = []
    unmatched_rows = []

    pair_id = 0

    for _, t in treated.sort_values(["created_week", "page_id"]).iterrows():
        cand = control.copy()

        for col in MATCH_COLS:
            cand = cand.loc[cand[col] == t[col]]

        cand = cand.loc[
            ~cand["page_id"].isin(used_controls)
        ].copy()

        if cand.empty:
            unmatched_rows.append(
                {
                    "treated_page_id": t["page_id"],
                    "treated_page_title": t["page_title"],
                    "created_week": t["created_week"],
                    "top_macro_topic": t["top_macro_topic"],
                    "en_exists_at_creation": t["en_exists_at_creation"],
                    "reason": "no_exact_control_available",
                }
            )
            continue

        c = cand.sample(n=1, random_state=random_state + pair_id).iloc[0]

        pair_id += 1
        used_controls.add(c["page_id"])

        matched_rows.append(
            {
                "pair_id": pair_id,

                "treated_page_id": t["page_id"],
                "treated_page_title": t["page_title"],

                "control_page_id": c["page_id"],
                "control_page_title": c["page_title"],

                "created_week": t["created_week"],
                "top_macro_topic": t["top_macro_topic"],
                "en_exists_at_creation": t["en_exists_at_creation"],

                "candidate_count_exact": len(cand),
            }
        )

    return pd.DataFrame(matched_rows), pd.DataFrame(unmatched_rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--treated-path", type=Path, required=True)
    parser.add_argument("--control-path", type=Path, required=True)
    parser.add_argument("--output-matched-path", type=Path, required=True)
    parser.add_argument("--output-unmatched-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)
    parser.add_argument("--random-state", type=int, default=42)

    args = parser.parse_args()
    setup_logger(args.log_path)

    treated = pd.read_parquet(args.treated_path)
    control = pd.read_parquet(args.control_path)

    logging.info("treated rows: %s", f"{len(treated):,}")
    logging.info("control rows: %s", f"{len(control):,}")

    matched, unmatched = exact_match(
        treated=treated,
        control=control,
        random_state=args.random_state,
    )

    args.output_matched_path.parent.mkdir(parents=True, exist_ok=True)
    matched.to_parquet(args.output_matched_path, index=False)

    args.output_unmatched_path.parent.mkdir(parents=True, exist_ok=True)
    unmatched.to_parquet(args.output_unmatched_path, index=False)

    logging.info("matched pairs: %s", f"{len(matched):,}")
    logging.info("unmatched treated: %s", f"{len(unmatched):,}")

    logging.info(
        "matched topic distribution:\n%s",
        matched["top_macro_topic"].value_counts(dropna=False).to_string()
        if len(matched) else "EMPTY",
    )

    logging.info(
        "matched en_exists distribution:\n%s",
        matched["en_exists_at_creation"].value_counts(dropna=False).to_string()
        if len(matched) else "EMPTY",
    )


if __name__ == "__main__":
    main()