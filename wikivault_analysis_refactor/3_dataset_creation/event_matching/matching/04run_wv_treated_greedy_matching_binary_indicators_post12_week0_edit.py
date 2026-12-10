#!/usr/bin/env python3
"""Rerun post12 binary matching with a nonbot edit on the never-WV control in week 0."""

from importlib import import_module


if __name__ == "__main__":
    import_module("04run_wv_treated_greedy_matching_binary_indicators_post12").main(require_week0_edit=True)
