#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
python 3_dataset_creation/event_matching/run_greedy_matching.py \
  --treated-snapshot-path data/3_analysis/quasi_exp/treated_event_snapshot_pre4_with_topics.parquet \
  --panel-path data/3_analysis/labor/final_page_week_panel.parquet \
  --control-topic-feature-path data/3_analysis/quasi_exp/potential_pool_topic_feature_table.parquet \
  --output-matched-path data/3_analysis/quasi_exp/topic_score_matched_pairs.parquet \
  --output-unmatched-path data/3_analysis/quasi_exp/topic_score_unmatched_treated.parquet \
  --log-path data/3_analysis/quasi_exp/topic_score_matching.log
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


TOPIC_COLS = [
    "STEM",
    "Culture",
    "Geography",
    "History_and_Society",
]

TOPIC_KEEP_COLS = [
    "page_id",
    "STEM",
    "Culture",
    "Geography",
    "History_and_Society",
    "top_macro_topic",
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


def attach_topic_scores(df: pd.DataFrame, topic_df: pd.DataFrame) -> pd.DataFrame:
    topic_df = topic_df[TOPIC_KEEP_COLS].drop_duplicates("page_id").copy()

    drop_cols = [c for c in TOPIC_KEEP_COLS if c != "page_id" and c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    out = df.merge(topic_df, on="page_id", how="left", validate="m:1")

    return out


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

    required = [
        "page_id",
        "week",
        "created_month",
        "pageviews_week",
        "nonbot_edits_week",
        "length_week_end",
        # "added_bytes_week",
        "removed_bytes_week",
        # "reverts_week",
        "has_wv_edit",
        "en_exists_at_creation",
        "STEM",
        "Culture",
        "Geography",
        "History_and_Society",
        "top_macro_topic",
    ]
    missing = [c for c in required if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {missing}")

    df = panel.copy()
    df["week"] = pd.to_datetime(df["week"], utc=True, errors="coerce")

    # Never-WV controls only.
    df = df.loc[df["has_wv_edit"] == False].copy()

    # Page must exist in anchor week.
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
            STEM=("STEM", "first"),
            Culture=("Culture", "first"),
            Geography=("Geography", "first"),
            History_and_Society=("History_and_Society", "first"),
            top_macro_topic=("top_macro_topic", "first"),
        )
    )

    support["has_full_pre4"] = support["pre_weeks_observed"].eq(4)

    lag_source_cols = {
        "pageviews_week": "pageviews",
        "nonbot_edits_week": "nonbot_edits",
        "length_week_end": "length",
        # "added_bytes_week": "added_bytes",
        "removed_bytes_week": "removed_bytes",
        # "reverts_week": "reverts",
    }

    lag_parts = []

    for lag in range(1, 5):
        lag_df = pre.loc[
            pre["rel_week"] == -lag,
            ["page_id", *lag_source_cols.keys()],
        ].copy()

        lag_df = lag_df.rename(
            columns={
                source_col: f"{prefix}_lag_{lag}"
                for source_col, prefix in lag_source_cols.items()
            }
        )

        lag_parts.append(lag_df)

    lags = lag_parts[0]

    for lag_df in lag_parts[1:]:
        lags = lags.merge(
            lag_df,
            on="page_id",
            how="outer",
            validate="one_to_one",
        )


    snap = support.merge(lags, on="page_id", how="left")

    if require_full_pre4:
        snap = snap.loc[snap["has_full_pre4"]].copy()

    return snap


def match_one_treated(
    treated_row: pd.Series,
    control_snapshot: pd.DataFrame,
    exact_cols: list[str],
    distance_cols: list[str],
    log_transform_cols: list[str],
    caliper: float | None = None,
    pageview_caliper_log: float | None = None,
    min_candidates_for_mahalanobis: int = 30,
    variance_epsilon: float = 1e-12,
    max_condition_number: float = 1e8,
) -> dict | None:
    if control_snapshot.empty:
        return None

    cand = control_snapshot.copy()

    for col in exact_cols:
        cand = cand.loc[cand[col] == treated_row[col]].copy()

    if cand.empty:
        return None

    candidate_count_after_exact = int(len(cand))

    # Feature-specific caliper on pre4 pageviews, in log1p scale.
    # Example: pageview_caliper_log=0.75 allows controls whose
    # log1p(pre4_pageviews_mean) is within 0.75 of the treated page.
    # Feature-specific caliper on each of the four pre-treatment
    # pageview lags, using the same log1p scale as matching.
    if pageview_caliper_log is not None:

        for lag in range(1, 5):
            col = f"pageviews_lag_{lag}"

            treated_pv = treated_row.get(col, np.nan)

            if pd.isna(treated_pv):
                return None

            cand = cand.loc[
                np.abs(
                    np.log1p(
                        np.clip(
                            cand[col].astype(float),
                            a_min=0,
                            a_max=None,
                        )
                    )
                    - np.log1p(max(float(treated_pv), 0.0))
                ) <= pageview_caliper_log
            ].copy()

            if cand.empty:
                return None

    candidate_count_after_pageview_caliper = int(len(cand))

    if treated_row[distance_cols].isna().any():
        return None

    cand = cand.dropna(subset=distance_cols).copy()

    if cand.empty:
        return None

    candidate_count_after_distance_na = int(len(cand))

    treated_features = treated_row[distance_cols].copy()
    control_features = cand[distance_cols].copy()

    X = pd.concat(
        [
            pd.DataFrame([treated_features.to_dict()]),
            control_features.reset_index(drop=True),
        ],
        ignore_index=True,
    ).astype(float)

    for col in log_transform_cols:
        X[col] = np.log1p(np.clip(X[col].to_numpy(dtype=float), a_min=0, a_max=None))

    use_mahalanobis = True
    fallback_reason = None

    if candidate_count_after_distance_na < min_candidates_for_mahalanobis:
        use_mahalanobis = False
        fallback_reason = f"candidate_count<{min_candidates_for_mahalanobis}"

    if use_mahalanobis:
        control_X = X.iloc[1:].to_numpy(dtype=float)
        variances = np.var(control_X, axis=0)

        if np.any(variances < variance_epsilon):
            use_mahalanobis = False
            fallback_reason = "near_zero_variance_feature"

    if use_mahalanobis:
        control_X = X.iloc[1:].to_numpy(dtype=float)

        try:
            cov = np.cov(control_X, rowvar=False)
            cov = np.atleast_2d(cov)

            cond_num = np.linalg.cond(cov)

            if not np.isfinite(cond_num) or cond_num > max_condition_number:
                use_mahalanobis = False
                fallback_reason = f"ill_conditioned_covariance(cond={cond_num:.2e})"
            else:
                VI = np.linalg.pinv(cov)

                treated_vec = X.iloc[0].to_numpy(dtype=float)
                control_mat = X.iloc[1:].to_numpy(dtype=float)

                diffs = control_mat - treated_vec
                dists = np.sqrt(np.einsum("ij,jk,ik->i", diffs, VI, diffs))

                if not np.all(np.isfinite(dists)):
                    use_mahalanobis = False
                    fallback_reason = "nonfinite_mahalanobis_distance"

        except Exception as e:
            use_mahalanobis = False
            fallback_reason = f"covariance_inversion_failed:{type(e).__name__}"

    if not use_mahalanobis:
        scaler = StandardScaler()
        Xz = scaler.fit_transform(X)

        treated_vec = Xz[0]
        control_mat = Xz[1:]

        dists = np.sqrt(((control_mat - treated_vec) ** 2).sum(axis=1))
        metric_name = "euclidean"
    else:
        metric_name = "mahalanobis"

    best_idx = int(np.argmin(dists))
    best_dist = float(dists[best_idx])

    if caliper is not None and best_dist > caliper:
        return None

    best_control = cand.iloc[best_idx]

    out = {
        "treated_page_id": treated_row["page_id"],
        "control_page_id": best_control["page_id"],
        "event_week": treated_row["event_week"],
        "distance": best_dist,
        "distance_metric": metric_name,
        "candidate_count_after_exact": candidate_count_after_exact,
        "candidate_count_after_pageview_caliper": candidate_count_after_pageview_caliper,
        "candidate_count_after_distance_na": candidate_count_after_distance_na,
        "treated_top_macro_topic": treated_row.get("top_macro_topic", None),
        "control_top_macro_topic": best_control.get("top_macro_topic", None),
    }

    for col in TOPIC_COLS:
        out[f"treated_{col}"] = treated_row.get(col, np.nan)
        out[f"control_{col}"] = best_control.get(col, np.nan)

    if fallback_reason is not None:
        out["fallback_reason"] = fallback_reason

    return out


def run_full_greedy_matcher(
    treated_snapshot: pd.DataFrame,
    panel: pd.DataFrame,
    exact_cols: list[str],
    distance_cols: list[str],
    log_transform_cols: list[str],
    caliper: float | None = None,
    pageview_caliper_log: float | None = None,
    require_full_pre4: bool = True,
    min_candidates_for_mahalanobis: int = 30,
    max_treated: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    treated = treated_snapshot.copy()

    treated["event_week"] = pd.to_datetime(treated["event_week"], utc=True, errors="coerce")
    panel["week"] = pd.to_datetime(panel["week"], utc=True, errors="coerce")

    if "is_midlife_treated" in treated.columns:
        treated = treated.loc[treated["is_midlife_treated"]].copy()

    if require_full_pre4 and "has_full_pre4" in treated.columns:
        treated = treated.loc[treated["has_full_pre4"]].copy()

    panel_max_week = panel["week"].max()
    treated = treated.loc[treated["event_week"] <= panel_max_week].copy()

    treated = treated.sort_values(["event_week", "page_id"]).reset_index(drop=True)

    if max_treated is not None:
        treated = treated.iloc[:max_treated].copy()

    logging.info("Treated sample size after filters: %s", f"{len(treated):,}")

    control_cache: dict[pd.Timestamp, pd.DataFrame] = {}

    used_controls: set[int] = set()
    matched_results: list[dict] = []
    unmatched_results: list[dict] = []

    for i, (_, row) in enumerate(treated.iterrows(), start=1):
        anchor_week = pd.Timestamp(row["event_week"])

        if anchor_week not in control_cache:
            control_cache[anchor_week] = build_control_snapshot_pre4_for_anchor_week(
                panel=panel,
                anchor_week=anchor_week,
                require_full_pre4=require_full_pre4,
            )

            logging.info(
                "Built control snapshot for %s with %s candidates before exact matching.",
                anchor_week,
                f"{len(control_cache[anchor_week]):,}",
            )

        control_snap = control_cache[anchor_week]

        if used_controls:
            control_snap_current = control_snap.loc[
                ~control_snap["page_id"].isin(used_controls)
            ].copy()
        else:
            control_snap_current = control_snap

        res = match_one_treated(
            treated_row=row,
            control_snapshot=control_snap_current,
            exact_cols=exact_cols,
            distance_cols=distance_cols,
            log_transform_cols=log_transform_cols,
            caliper=caliper,
            pageview_caliper_log=pageview_caliper_log,
            min_candidates_for_mahalanobis=min_candidates_for_mahalanobis,
        )

        if res is None:
            unmatched_results.append(
                {
                    "treated_page_id": row["page_id"],
                    "event_week": row["event_week"],
                    "created_month": row.get("created_month", None),
                    "en_exists_at_creation": row.get("en_exists_at_creation", None),
                    "top_macro_topic": row.get("top_macro_topic", None),
                    "reason": "no_match_found",
                }
            )
        else:
            matched_results.append(res)
            used_controls.add(int(res["control_page_id"]))

        if i % 100 == 0 or i == len(treated):
            logging.info(
                "Processed %s / %s treated | matched=%s | unmatched=%s | used_controls=%s",
                f"{i:,}",
                f"{len(treated):,}",
                f"{len(matched_results):,}",
                f"{len(unmatched_results):,}",
                f"{len(used_controls):,}",
            )

    return pd.DataFrame(matched_results), pd.DataFrame(unmatched_results)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Greedy 1:1 event matching with Lift Wing topic scores in distance features."
    )

    parser.add_argument("--treated-snapshot-path", type=Path, required=True)
    parser.add_argument("--panel-path", type=Path, required=True)
    parser.add_argument("--control-topic-feature-path", type=Path, required=True)

    parser.add_argument("--output-matched-path", type=Path, required=True)
    parser.add_argument("--output-unmatched-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)

    parser.add_argument("--max-treated", type=int, default=None)
    parser.add_argument("--caliper", type=float, default=None)
    parser.add_argument("--min-candidates-for-mahalanobis", type=int, default=30)
    parser.add_argument(
        "--pageview-caliper-log",
        type=float,
        default=None,
        help=(
            "Optional caliper applied separately to each pageviews_lag_1 through "
            "pageviews_lag_4 on the log1p scale. "
            "Example: 0.75 requires every lag to differ by at most 0.75."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_path)

    logging.info("Loading treated snapshot: %s", args.treated_snapshot_path)
    treated_snapshot = pd.read_parquet(args.treated_snapshot_path)
    logging.info("treated_snapshot shape: %s x %s", f"{len(treated_snapshot):,}", treated_snapshot.shape[1])

    logging.info("Loading panel: %s", args.panel_path)
    panel = pd.read_parquet(args.panel_path)
    logging.info("panel shape: %s x %s", f"{len(panel):,}", panel.shape[1])

    logging.info("Loading control topic features: %s", args.control_topic_feature_path)
    control_topics = pd.read_parquet(args.control_topic_feature_path)
    logging.info("control_topics shape: %s x %s", f"{len(control_topics):,}", control_topics.shape[1])

    missing_treated_topics = [c for c in TOPIC_KEEP_COLS if c not in treated_snapshot.columns]
    if missing_treated_topics:
        raise ValueError(
            "Treated snapshot must already include topic columns. "
            f"Missing: {missing_treated_topics}"
        )

    missing_control_topics = [c for c in TOPIC_KEEP_COLS if c not in control_topics.columns]
    if missing_control_topics:
        raise ValueError(f"Control topic feature table missing columns: {missing_control_topics}")

    logging.info("Merging control topic scores into weekly panel...")
    panel = attach_topic_scores(panel, control_topics)

    # Keep only potential-pool pages after topic merge.
    panel = panel.loc[panel["STEM"].notna()].copy()
    logging.info("panel after restricting to potential topic pool: %s x %s", f"{len(panel):,}", panel.shape[1])

    exact_cols = [
        "created_month",
        "en_exists_at_creation",
    ]

    distance_cols = [
        "pageviews_lag_1",
        "pageviews_lag_2",
        "pageviews_lag_3",
        "pageviews_lag_4",

        "nonbot_edits_lag_1",
        "nonbot_edits_lag_2",
        "nonbot_edits_lag_3",
        "nonbot_edits_lag_4",

        "length_lag_1",
        "length_lag_2",
        "length_lag_3",
        "length_lag_4",

        # "reverts_lag_1",
        # "reverts_lag_2",
        # "reverts_lag_3",
        # "reverts_lag_4",

        "removed_bytes_lag_1",
        "removed_bytes_lag_2",
        "removed_bytes_lag_3",
        "removed_bytes_lag_4",

        "STEM",
        "Culture",
        "Geography",
        "History_and_Society",
    ]

    log_transform_cols = [
        "pageviews_lag_1",
        "pageviews_lag_2",
        "pageviews_lag_3",
        "pageviews_lag_4",

        # "nonbot_edits_lag_1",
        # "nonbot_edits_lag_2",
        # "nonbot_edits_lag_3",
        # "nonbot_edits_lag_4",

        "length_lag_1",
        "length_lag_2",
        "length_lag_3",
        "length_lag_4",

        # "removed_bytes_lag_1",
        # "removed_bytes_lag_2",
        # "removed_bytes_lag_3",
        # "removed_bytes_lag_4",
    ]

    logging.info("exact_cols=%s", exact_cols)
    logging.info("distance_cols=%s", distance_cols)
    logging.info("log_transform_cols=%s", log_transform_cols)
    logging.info("caliper=%s", args.caliper)

    matched_pairs, unmatched_treated = run_full_greedy_matcher(
        treated_snapshot=treated_snapshot,
        panel=panel,
        exact_cols=exact_cols,
        distance_cols=distance_cols,
        log_transform_cols=log_transform_cols,
        caliper=args.caliper,
        pageview_caliper_log=args.pageview_caliper_log,
        require_full_pre4=True,
        min_candidates_for_mahalanobis=args.min_candidates_for_mahalanobis,
        max_treated=args.max_treated,
    )

    args.output_matched_path.parent.mkdir(parents=True, exist_ok=True)
    matched_pairs.to_parquet(args.output_matched_path, index=False)

    args.output_unmatched_path.parent.mkdir(parents=True, exist_ok=True)
    unmatched_treated.to_parquet(args.output_unmatched_path, index=False)

    logging.info("Saved matched pairs: %s", args.output_matched_path)
    logging.info("Saved unmatched treated: %s", args.output_unmatched_path)

    logging.info("=== Final summary ===")
    logging.info("matched_pairs: %s", f"{len(matched_pairs):,}")
    logging.info("unmatched_treated: %s", f"{len(unmatched_treated):,}")
    logging.info("pageview_caliper_log=%s", args.pageview_caliper_log)

    if len(matched_pairs) > 0:
        logging.info(
            "distance_metric distribution:\n%s",
            matched_pairs["distance_metric"].value_counts(dropna=False).to_string(),
        )
        logging.info(
            "distance summary:\n%s",
            matched_pairs["distance"].describe().to_string(),
        )
        if "fallback_reason" in matched_pairs.columns:
            logging.info(
                "fallback_reason distribution:\n%s",
                matched_pairs["fallback_reason"].value_counts(dropna=False).to_string(),
            )

        logging.info(
            "treated_top_macro_topic distribution:\n%s",
            matched_pairs["treated_top_macro_topic"].value_counts(dropna=False).to_string(),
        )
        logging.info(
            "control_top_macro_topic distribution:\n%s",
            matched_pairs["control_top_macro_topic"].value_counts(dropna=False).to_string(),
        )


if __name__ == "__main__":
    main()