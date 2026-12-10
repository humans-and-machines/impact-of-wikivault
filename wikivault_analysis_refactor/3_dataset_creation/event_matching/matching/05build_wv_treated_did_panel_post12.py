#!/usr/bin/env python3
"""Build the existing-pages DiD panel for event weeks -4 through +12."""

import argparse
from importlib import import_module
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--week0-edit", action="store_true", help="Use the week-0 edit matching variant.")
    args = parser.parse_args()
    suffix = "post12_week0_edit" if args.week0_edit else "post12"
    data_dir = Path(__file__).resolve().parents[3] / "data" / "3_analysis"
    quasi_exp = data_dir / "quasi_exp" / "binary"
    builder = import_module("05build_wv_treated_did_panel")
    builder.main([
        "--matched-pairs", str(quasi_exp / f"matched_pairs_binary_caliper_p075_{suffix}.parquet"),
        "--weekly-panel", str(data_dir / "labor" / "final_page_week_panel_uniqusers.parquet"),
        "--output", str(quasi_exp / f"matched_event_panel_caliper075_binary_{suffix}.parquet"),
        "--log-path", str(quasi_exp / f"matched_event_panel_caliper075_binary_{suffix}.log"),
        "--post-weeks", "12",
        "--schema-reference", str(quasi_exp / "matched_event_panel_caliper075_binary.parquet"),
    ])


if __name__ == "__main__":
    main()
