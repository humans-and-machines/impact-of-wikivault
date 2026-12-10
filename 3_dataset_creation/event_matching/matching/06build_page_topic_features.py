#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd


TOPICAL_LABELS = [
    "People",
    "Place",
    "History",
    "Science",
    "Technology",
    "Culture",
    "Politics_Law",
    "Sports",
    "Economy_Business",
    "Education",
    "Transport",
    "Religion",
    "Organization",
]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def normalize_category(x) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("_", " ").lower().strip()


def parse_labels(x) -> list[str]:
    if isinstance(x, list):
        return x
    if isinstance(x, tuple):
        return list(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if x is None:
        return ["Other"]
    if isinstance(x, float) and pd.isna(x):
        return ["Other"]
    if isinstance(x, str):
        x = x.strip()
        if x == "" or x.lower() == "nan":
            return ["Other"]
        try:
            y = ast.literal_eval(x)
            if isinstance(y, list):
                return y
            if isinstance(y, tuple):
                return list(y)
        except Exception:
            return ["Other"]
    return ["Other"]


def build_page_topic_features(
    page_category_path: Path,
    category_topic_map_path: Path,
    output_path: Path,
) -> None:
    page_cat = read_table(page_category_path)
    cat_map = read_table(category_topic_map_path)

    required_page_cat = {"page_id", "category"}
    required_cat_map = {"category", "final_labels"}

    missing_page_cat = required_page_cat - set(page_cat.columns)
    missing_cat_map = required_cat_map - set(cat_map.columns)

    if missing_page_cat:
        raise ValueError(f"page_category file missing columns: {missing_page_cat}")
    if missing_cat_map:
        raise ValueError(f"category_topic_map file missing columns: {missing_cat_map}")

    page_cat = page_cat[["page_id", "category"]].copy()
    cat_map = cat_map[["category", "final_labels"]].copy()

    page_cat["category_norm"] = page_cat["category"].map(normalize_category)
    cat_map["category_norm"] = cat_map["category"].map(normalize_category)
    cat_map["final_labels"] = cat_map["final_labels"].map(parse_labels)

    page_cat_labeled = page_cat.merge(
        cat_map[["category_norm", "final_labels"]],
        on="category_norm",
        how="left",
    )

    page_cat_labeled["final_labels"] = page_cat_labeled["final_labels"].map(parse_labels)

    # Category-level topic indicators
    for lab in TOPICAL_LABELS:
        page_cat_labeled[f"topic_{lab}"] = page_cat_labeled["final_labels"].map(
            lambda xs, lab=lab: lab in xs
        )

    topic_cols = [f"topic_{lab}" for lab in TOPICAL_LABELS]

    # Page-level aggregation: topic exists if any category has that topic.
    page_topic = (
        page_cat_labeled
        .groupby("page_id", as_index=False)[topic_cols]
        .max()
    )

    page_topic["n_topics"] = page_topic[topic_cols].sum(axis=1).astype(int)
    page_topic["has_any_topic"] = page_topic["n_topics"] > 0

    def make_topic_list(row):
        return [lab for lab in TOPICAL_LABELS if bool(row[f"topic_{lab}"])]

    page_topic["topic_list"] = page_topic.apply(make_topic_list, axis=1)

    # Optional deterministic primary topic for simpler matching variants.
    primary_priority = [
        "People",
        "Place",
        "Culture",
        "Sports",
        "Politics_Law",
        "History",
        "Science",
        "Technology",
        "Education",
        "Transport",
        "Economy_Business",
        "Religion",
        "Organization",
    ]

    def assign_primary_topic(row):
        for lab in primary_priority:
            if bool(row[f"topic_{lab}"]):
                return lab
        return "Other"

    page_topic["primary_topic"] = page_topic.apply(assign_primary_topic, axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_topic.to_parquet(output_path, index=False)

    print(f"Saved: {output_path}")
    print("Rows:", len(page_topic))
    print("Page topic coverage:", page_topic["has_any_topic"].mean())
    print(page_topic["n_topics"].describe())
    print(page_topic["primary_topic"].value_counts().head(20))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--page-category-path", type=Path, required=True)
    parser.add_argument("--category-topic-map-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    args = parser.parse_args()

    build_page_topic_features(
        page_category_path=args.page_category_path,
        category_topic_map_path=args.category_topic_map_path,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()