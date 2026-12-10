#!/usr/bin/env python3
"""Rematch week-0 edit controls with explicit pre-event balance targets."""

from importlib import import_module


if __name__ == "__main__":
    import_module("04run_wv_treated_greedy_matching_binary_indicators_post12").main(
        require_week0_edit=True, balance_target=0.10,
    )
