#!/usr/bin/env python3
"""Rerun binary-indicator matching with complete weeks -4 through +12."""

from importlib import import_module
from pathlib import Path


def main(*, require_week0_edit: bool = False, balance_target: float | None = None) -> None:
    data_dir = Path(__file__).resolve().parents[3] / "data" / "3_analysis"
    quasi_exp = data_dir / "quasi_exp"
    binary = quasi_exp / "binary"
    suffix = "post12_week0_edit" if require_week0_edit else "post12"
    if balance_target is not None:
        suffix += f"_balance{balance_target:g}"
    args = [
        "--treated-snapshot-path", str(binary / "treated_event_snapshot_pre4_binary_with_topics.parquet"),
        "--panel-path", str(data_dir / "labor" / "final_page_week_panel_uniqusers.parquet"),
        "--control-topic-feature-path", str(quasi_exp / "wv_treated" / "potential_pool_topic_feature_table.parquet"),
        "--output-matched-path", str(binary / f"matched_pairs_binary_caliper_p075_{suffix}.parquet"),
        "--output-unmatched-path", str(binary / f"unmatched_treated_binary_caliper_p075_{suffix}.parquet"),
        "--log-path", str(binary / f"matching_binary_caliper_p075_{suffix}.log"),
        "--pageview-caliper-log", "0.75",
        "--post-weeks", "12",
    ]
    if require_week0_edit:
        args.append("--require-week0-edit")
    if balance_target is not None:
        args.extend(["--balance-target", str(balance_target)])
    matcher = import_module("04run_wv_treated_greedy_matching_binary_indicators")
    matcher.main(args)


if __name__ == "__main__":
    main()
