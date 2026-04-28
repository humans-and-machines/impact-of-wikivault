#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ============================================================
# Logging
# ============================================================
TOPIC_COLS = [
    "topic_People",
    "topic_Place",
    "topic_History",
    "topic_Science",
    "topic_Technology",
    "topic_Culture",
    "topic_Politics_Law",
    "topic_Sports",
    "topic_Economy_Business",
    "topic_Education",
    "topic_Transport",
    "topic_Religion",
    "topic_Organization",
]

def attach_page_topics(df: pd.DataFrame, page_topic: pd.DataFrame) -> pd.DataFrame:
    # Avoid _x/_y suffixes if df already has topic columns
    drop_cols = ["n_topics", "has_any_topic"] + TOPIC_COLS
    df_clean = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    keep_cols = ["page_id", "n_topics", "has_any_topic"] + TOPIC_COLS
    page_topic_clean = page_topic[keep_cols].drop_duplicates("page_id").copy()

    out = df_clean.merge(page_topic_clean, on="page_id", how="left")

    for col in TOPIC_COLS:
        out[col] = out[col].fillna(False).astype(bool)

    out["n_topics"] = out["n_topics"].fillna(0).astype(int)
    out["has_any_topic"] = out["has_any_topic"].fillna(False).astype(bool)

    print(out.columns.tolist())

    return out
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


# ============================================================
# Control snapshot builder
# ============================================================

def build_control_snapshot_pre4_for_anchor_week(
    panel: pd.DataFrame,
    anchor_week: pd.Timestamp,
    require_full_pre4: bool = True,
) -> pd.DataFrame:
    """
    Build one-row-per-control-page snapshot for a given anchor_week.

    Control definition:
    - never-WV pages only (has_wv_edit == False)
    - page must exist at anchor_week
    - pre window is anchor_week-4 to anchor_week-1
    """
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
        "added_bytes_week",
        "removed_bytes_week",
        "reverts_week",
        "has_wv_edit",
        "en_exists_at_creation",
    ]
    missing = [c for c in required if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {missing}")

    df = panel.copy()
    df["week"] = pd.to_datetime(df["week"], utc=True, errors="coerce")

    # Never-WV only
    df = df.loc[df["has_wv_edit"] == False].copy()

    # Keep pages alive at anchor_week
    alive_ids = df.loc[df["week"] == anchor_week, "page_id"].unique()
    df = df.loc[df["page_id"].isin(alive_ids)].copy()

    # Relative week wrt anchor
    df["rel_week"] = ((df["week"] - anchor_week).dt.days // 7).astype("Int64")

    # Keep pre4 rows only
    pre = df.loc[df["rel_week"].between(-4, -1, inclusive="both")].copy()

    if pre.empty:
        return pd.DataFrame()

    # Support
    optional_topic_cols = ["has_any_topic", "n_topics"] + TOPIC_COLS
    keep_topic_cols = [c for c in optional_topic_cols if c in pre.columns]

    support_agg = {
        "event_week": ("week", lambda s: anchor_week),
        "created_month": ("created_month", "first"),
        "en_exists_at_creation": ("en_exists_at_creation", "first"),
        "pre_weeks_observed": ("week", "nunique"),
    }

    for col in keep_topic_cols:
        support_agg[col] = (col, "first")

    support = pre.groupby("page_id", as_index=False).agg(**support_agg)
    support["has_full_pre4"] = support["pre_weeks_observed"].eq(4)
    
    # lag_1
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

    # pre4 summaries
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


# ============================================================
# Match one treated
# ============================================================

def match_one_treated(
    treated_row: pd.Series,
    control_snapshot: pd.DataFrame,
    exact_cols: list[str],
    distance_cols: list[str],
    caliper: float | None = None,
    log_transform_cols: list[str] | None = None,
    min_candidates_for_mahalanobis: int = 30,
    variance_epsilon: float = 1e-12,
    max_condition_number: float = 1e8,
    require_shared_topic: bool = False,
    topic_cols: list[str] | None = None
) -> dict | None:
    """
    Match one treated row to one control row using:
    - Mahalanobis distance when stable
    - fallback to z-scored Euclidean distance when not stable
    """
    if control_snapshot.empty:
        return None

    log_transform_cols = log_transform_cols or []

    cand = control_snapshot.copy()

    # Exact matching
    for col in exact_cols:
        cand = cand.loc[cand[col] == treated_row[col]].copy()

    if cand.empty:
        return None
    
    candidate_count_after_exact = int(len(cand))

    # Shared-topic hard constraint.
    # Other-only pages are excluded because has_any_topic=False.
    if require_shared_topic:
        if topic_cols is None:
            raise ValueError("topic_cols must be provided when require_shared_topic=True")

        if not bool(treated_row.get("has_any_topic", False)):
            return None

        cand = cand.loc[cand["has_any_topic"]].copy()
        if cand.empty:
            return None

        treated_vec = treated_row[topic_cols].astype(bool).to_numpy()
        control_mat = cand[topic_cols].astype(bool).to_numpy()

        shared_counts = (control_mat & treated_vec).sum(axis=1)
        cand = cand.loc[shared_counts >= 1].copy()

        if cand.empty:
            return None
    # Drop rows missing distance features
    if treated_row[distance_cols].isna().any():
        return None

    cand = cand.dropna(subset=distance_cols).copy()
    if cand.empty:
        return None

    candidate_count_after_topic = int(len(cand))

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

    if candidate_count_after_topic < min_candidates_for_mahalanobis:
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

    if len(dists) == 0:
        return None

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
        "candidate_count_after_topic": candidate_count_after_topic
    }
    if require_shared_topic:
        out["treated_n_topics"] = int(treated_row.get("n_topics", 0))
        out["control_n_topics"] = int(best_control.get("n_topics", 0))


    if fallback_reason is not None:
        out["fallback_reason"] = fallback_reason

    return out


# ============================================================
# Full greedy matcher
# ============================================================

def run_full_greedy_matcher(
    treated_snapshot: pd.DataFrame,
    panel: pd.DataFrame,
    exact_cols: list[str],
    distance_cols: list[str],
    log_transform_cols: list[str],
    caliper: float | None = None,
    min_age_weeks: int = 4,
    require_full_pre4: bool = True,
    min_candidates_for_mahalanobis: int = 30,
    max_treated: int | None = None,
    require_shared_topic: bool = False,
    topic_cols: list[str] | None= None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Greedy 1:1 matching without replacement.

    Returns
    -------
    matched_pairs : pd.DataFrame
    unmatched_treated : pd.DataFrame
    """
    treated = treated_snapshot.copy()

    # Main treated sample
    treated = treated.loc[treated["is_midlife_treated"]].copy()
    if require_full_pre4:
        treated = treated.loc[treated["has_full_pre4"]].copy()

    panel_max_week = pd.to_datetime(panel["week"], utc=True).max()

    treated = treated.loc[treated["event_week"] <= panel_max_week].copy()
    # Stable order
    treated = treated.sort_values(["event_week", "page_id"]).reset_index(drop=True)

    if max_treated is not None:
        treated = treated.iloc[:max_treated].copy()

    logging.info("Treated sample size after filters: %s", f"{len(treated):,}")

    # Cache control snapshots by anchor week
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
                require_full_pre4=True,
            )
            logging.info(
                "Built control snapshot for %s with %s candidates before exact matching.",
                anchor_week,
                f"{len(control_cache[anchor_week]):,}",
            )

        control_snap = control_cache[anchor_week]

        # Without replacement: remove already-used controls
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
            caliper=caliper,
            log_transform_cols=log_transform_cols,
            min_candidates_for_mahalanobis=min_candidates_for_mahalanobis,
            require_shared_topic=require_shared_topic,
            topic_cols=topic_cols,
        )

        if res is None:
            unmatched_results.append({
                "treated_page_id": row["page_id"],
                "event_week": row["event_week"],
                "created_month": row["created_month"],
                "has_any_topic": row.get("has_any_topic", False),
                "n_topics": row.get("n_topics", 0),
                "reason": "no_match_found",
            })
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

    matched_pairs = pd.DataFrame(matched_results)
    unmatched_treated = pd.DataFrame(unmatched_results)

    return matched_pairs, unmatched_treated


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run full greedy 1:1 matching without replacement."
    )
    parser.add_argument(
        "--treated-snapshot-path",
        type=Path,
        required=True,
        help="Path to treated_event_snapshot_pre4.parquet",
    )
    parser.add_argument(
        "--panel-path",
        type=Path,
        required=True,
        help="Path to final_page_week_panel.parquet",
    )
    parser.add_argument(
        "--output-matched-path",
        type=Path,
        required=True,
        help="Path to save matched_pairs.parquet",
    )
    parser.add_argument(
        "--output-unmatched-path",
        type=Path,
        required=True,
        help="Path to save unmatched_treated.parquet",
    )
    parser.add_argument(
        "--log-path",
        type=Path,
        required=True,
        help="Path to save log file",
    )
    parser.add_argument(
        "--min-age-weeks",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--max-treated",
        type=int,
        default=None,
        help="Optional cap for debugging.",
    )
    parser.add_argument(
        "--caliper",
        type=float,
        default=None,
        help="Optional caliper. Leave unset for first full run.",
    )
    parser.add_argument(
        "--page-topic-path",
        type=Path,
        default=None,
        help="Optional path to page_topic_features.parquet",
    )
    parser.add_argument(
        "--require-shared-topic",
        action="store_true",
        help="Require treated/control to share at least one topical label. Other-only pages are unmatched.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_path)

    logging.info("Loading treated snapshot from: %s", args.treated_snapshot_path)
    treated_snapshot = pd.read_parquet(args.treated_snapshot_path)
    logging.info("treated_snapshot shape: %s x %s", f"{len(treated_snapshot):,}", treated_snapshot.shape[1])

    logging.info("Loading panel from: %s", args.panel_path)
    panel = pd.read_parquet(args.panel_path)
    logging.info("panel shape: %s x %s", f"{len(panel):,}", panel.shape[1])

    if args.require_shared_topic:
        if args.page_topic_path is None:
            raise ValueError("page_topic_path must be provided when require_shared_topic=True")

        logging.info("Loading page topic features from: %s", args.page_topic_path)
        page_topic = pd.read_parquet(args.page_topic_path)
        
        needed_topic_cols = ["page_id", "n_topics", "has_any_topic"] + TOPIC_COLS
        missing = [c for c in needed_topic_cols if c not in page_topic.columns]
        if missing:
            raise ValueError(f"Missing columns in page_topic: {missing}")
        
        page_topic = page_topic[needed_topic_cols].copy()

        logging.info("Merging page topic features into treated snapshot and panel...")
        treated_snapshot = attach_page_topics(treated_snapshot, page_topic)
        panel = attach_page_topics(panel, page_topic)

        logging.info(
            "Treated as any_topic mean: %.4f",
            treated_snapshot["has_any_topic"].mean()
        )
    exact_cols = [
        "created_month",
        "en_exists_at_creation",
    ]

    distance_cols = [
        "pageviews_lag_1",
        "pre4_pageviews_mean",
        "nonbot_edits_lag_1",
        "pre4_nonbot_edits_sum",
        "length_lag_1",
    ]

    log_transform_cols = [
        "pageviews_lag_1",
        "pre4_pageviews_mean",
        "length_lag_1",
    ]

    logging.info("Starting full greedy matching...")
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
        min_age_weeks=args.min_age_weeks,
        require_full_pre4=True,
        min_candidates_for_mahalanobis=30,
        max_treated=args.max_treated,
        require_shared_topic=args.require_shared_topic,
        topic_cols=TOPIC_COLS if args.require_shared_topic else None,
    )

    args.output_matched_path.parent.mkdir(parents=True, exist_ok=True)
    matched_pairs.to_parquet(args.output_matched_path, index=False)

    args.output_unmatched_path.parent.mkdir(parents=True, exist_ok=True)
    unmatched_treated.to_parquet(args.output_unmatched_path, index=False)

    logging.info("Saved matched pairs to: %s", args.output_matched_path)
    logging.info("Saved unmatched treated to: %s", args.output_unmatched_path)

    logging.info("=== Final summary ===")
    logging.info("matched_pairs: %s", f"{len(matched_pairs):,}")
    logging.info("unmatched_treated: %s", f"{len(unmatched_treated):,}")

    if len(matched_pairs) > 0:
        logging.info("distance_metric distribution:\n%s", matched_pairs["distance_metric"].value_counts(dropna=False).to_string())
        logging.info("distance summary:\n%s", matched_pairs["distance"].describe().to_string())

        if "fallback_reason" in matched_pairs.columns:
            logging.info("fallback_reason distribution:\n%s", matched_pairs["fallback_reason"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()