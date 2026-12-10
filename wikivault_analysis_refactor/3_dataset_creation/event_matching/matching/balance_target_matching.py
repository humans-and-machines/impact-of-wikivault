"""Select disjoint event-matched pairs subject to covariate mean balance."""

import logging

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, vstack


def matching_values(frame, columns, log_columns):
    values = frame[columns].to_numpy(dtype=float, copy=True)
    log_indices = [columns.index(col) for col in log_columns]
    values[:, log_indices] = np.log1p(values[:, log_indices].clip(min=0))
    return values


def match_with_balance_targets(
    treated, snapshots, exact_cols, columns, log_columns,
    pageview_caliper, length_caliper, target, topic_cols,
):
    treated_values = matching_values(treated, columns, log_columns)
    # Use a fixed reference SD so the mean-balance constraints are linear.
    scale = np.nanstd(treated_values, axis=0, ddof=1)
    scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
    pageview_idx = [columns.index(f"pageviews_lag_{lag}") for lag in range(1, 5)]
    length_idx = columns.index("length_lag_1")
    edge_frames = []
    differences = []

    for rows, controls in snapshots:
        if controls.empty:
            continue
        control_values = matching_values(controls, columns, log_columns)
        complete = np.isfinite(control_values).all(axis=1)
        by_stratum = controls.groupby(exact_cols).indices
        for index, row in rows.iterrows():
            observed = treated_values[index]
            stratum = tuple(row[col] for col in exact_cols)
            candidates = by_stratum.get(stratum)
            if candidates is None or not np.isfinite(observed).all():
                continue
            delta = observed - control_values[candidates]
            pageview_ok = np.ones(len(candidates), dtype=bool)
            if pageview_caliper is not None:
                pageview_ok = (np.abs(delta[:, pageview_idx]) <= pageview_caliper).all(axis=1)
            complete_after_pageview = pageview_ok & complete[candidates]
            eligible = complete_after_pageview & (np.abs(delta[:, length_idx]) <= length_caliper)
            if not eligible.any():
                continue
            selected = controls.iloc[candidates[eligible]]
            differences.append(delta[eligible] / scale)
            edges = selected[["page_id", "top_macro_topic", *topic_cols]].rename(
                columns={"page_id": "control_page_id", "top_macro_topic": "control_top_macro_topic",
                         **{col: f"control_{col}" for col in topic_cols}}
            ).copy()
            edges["treated_index"] = index
            edges["candidate_count_after_exact"] = len(candidates)
            edges["candidate_count_after_pageview_caliper"] = int(pageview_ok.sum())
            edges["candidate_count_after_distance_na"] = int(complete_after_pageview.sum())
            edge_frames.append(edges)
        logging.info("Collected candidates for event week %s", rows["event_week"].iloc[0])

    if not edge_frames:
        raise ValueError("No candidate pairs passed the balance rematch calipers.")
    edges = pd.concat(edge_frames, ignore_index=True)
    delta = np.concatenate(differences)
    distance = np.sqrt((delta ** 2).sum(axis=1))
    n_edges = len(edges)
    control_codes, control_ids = pd.factorize(edges["control_page_id"])
    edge_indices = np.arange(n_edges)
    treated_index = edges["treated_index"].to_numpy()
    uniqueness = csc_matrix(
        (np.ones(2 * n_edges),
         (np.r_[treated_index, len(treated) + control_codes], np.tile(edge_indices, 2))),
        shape=(len(treated) + len(control_ids), n_edges),
    )
    # Bound each standardized mean difference in both directions.
    upper = np.r_[np.ones(uniqueness.shape[0]), np.zeros(2 * len(columns))]
    logging.info("Solving balance rematch over %s edges with target %.3f", n_edges, target)
    # The total distance penalty is bounded below one, so cardinality comes first.
    tie_break = distance / (1 + distance.max()) / (len(treated) + 1)
    tolerance = np.full(len(columns), target)
    best = None
    best_score = (np.inf, np.inf, 0)
    for attempt in range(5):
        constraints = vstack([uniqueness, csc_matrix(delta.T - tolerance[:, None]),
                              csc_matrix(-delta.T - tolerance[:, None])], format="csc")
        result = milp(
            -np.ones(n_edges) + tie_break,
            integrality=np.ones(n_edges),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(constraints, -np.inf, upper),
            options={"time_limit": 120, "mip_rel_gap": 0.005},
        )
        logging.info("Balance solver pass %s: %s; relative gap: %s",
                     attempt + 1, result.message, getattr(result, "mip_gap", None))
        if result.x is None:
            break
        chosen = result.x > 0.5
        if chosen.sum() < 2 or np.any(constraints @ chosen.astype(float) > upper + 1e-7):
            break

        # Check the reported SMD denominator on the selected sample. Tighten
        # the linear constraints for covariates with smaller matched variances.
        treated_selected = treated_values[treated_index[chosen]] / scale
        control_selected = treated_selected - delta[chosen]
        pooled_sd = np.sqrt(
            (treated_selected.var(axis=0, ddof=1) + control_selected.var(axis=0, ddof=1)) / 2
        )
        mean_difference = np.abs(delta[chosen].mean(axis=0))
        abs_smd = np.divide(
            mean_difference, pooled_sd,
            out=np.where(mean_difference > 0, np.inf, 0.0), where=pooled_sd > 0,
        )
        over_target = abs_smd > target + 1e-9
        score = (int(over_target.sum()), float(abs_smd.max()), -int(chosen.sum()))
        logging.info("Selected %s pairs; %s covariates over target; max |SMD| %.4f",
                     chosen.sum(), score[0], score[1])
        if score < best_score:
            best, best_score = chosen, score
        if not over_target.any():
            break
        tolerance[over_target] = np.minimum(
            0.95 * tolerance[over_target], 0.95 * target * pooled_sd[over_target]
        )
    if best is None:
        raise RuntimeError("Balance solver returned no feasible matching with at least two pairs.")
    chosen = best
    matched = edges.loc[chosen].reset_index(drop=True)
    matched_treated = treated.iloc[matched.pop("treated_index")].reset_index(drop=True)
    matched["treated_page_id"] = matched_treated["page_id"]
    matched["event_week"] = matched_treated["event_week"]
    matched["treated_top_macro_topic"] = matched_treated["top_macro_topic"]
    for col in topic_cols:
        matched[f"treated_{col}"] = matched_treated[col]
    matched["distance"] = distance[chosen]
    matched["distance_metric"] = "standardized_euclidean"
    matched["fallback_reason"] = pd.Series(pd.NA, index=matched.index, dtype="string")
    matched = matched[[
        "treated_page_id", "control_page_id", "event_week", "distance", "distance_metric",
        "candidate_count_after_exact", "candidate_count_after_pageview_caliper",
        "candidate_count_after_distance_na", "treated_top_macro_topic", "control_top_macro_topic",
        *(f"{side}_{col}" for col in topic_cols for side in ("treated", "control")),
        "fallback_reason",
    ]]
    unmatched = treated.loc[~treated.index.isin(treated_index[chosen]),
                            ["page_id", "event_week", *exact_cols, "top_macro_topic"]].copy()
    unmatched["reason"] = np.where(unmatched.index.isin(treated_index),
                                   "excluded_by_balance_rematch", "no_eligible_control")
    return matched, unmatched.rename(columns={"page_id": "treated_page_id"})
