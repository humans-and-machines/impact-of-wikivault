#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd


TOPIC_COLS = [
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


def require_columns(df: pd.DataFrame, required: list[str], df_name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required columns: {missing}")


def build_wv_created_pages(
    pages: pd.DataFrame,
    min_created_date: str = "2025-04-01",
) -> tuple[pd.DataFrame, dict]:

    required_cols = [
        "page_id",
        "page_namespace",
        "page_is_redirect",
        "page_title",
        "page_created_timestamp",
        "initial_wv_edit_timestamp",
        "wv_edited",
        "en_page_id",
        "en_page_creation_timestamp",
    ]
    require_columns(pages, required_cols, "pages")

    df = pages.copy()

    df["page_created_timestamp"] = pd.to_datetime(
        df["page_created_timestamp"], utc=True, errors="coerce"
    )
    df["initial_wv_edit_timestamp"] = pd.to_datetime(
        df["initial_wv_edit_timestamp"], utc=True, errors="coerce"
    )
    df["en_page_creation_timestamp"] = pd.to_datetime(
        df["en_page_creation_timestamp"], utc=True, errors="coerce"
    )

    min_created_ts = pd.Timestamp(min_created_date, tz="UTC")

    raw_n = len(df)

    df = df.loc[
        (df["page_namespace"] == 0)
        & (~df["page_is_redirect"].fillna(False).astype(bool))
        & df["page_created_timestamp"].notna()
        & (df["page_created_timestamp"] >= min_created_ts)
    ].copy()

    after_population_filter_n = len(df)

    df["created_date"] = df["page_created_timestamp"].dt.date
    df["created_month"] = df["page_created_timestamp"].dt.to_period("M").astype(str)

    df["en_exists_at_creation"] = (
        df["en_page_id"].notna()
        & df["en_page_creation_timestamp"].notna()
        & (df["en_page_creation_timestamp"] <= df["page_created_timestamp"])
    )

    df["is_wv_created_same_timestamp"] = (
        df["initial_wv_edit_timestamp"].notna()
        & (df["initial_wv_edit_timestamp"] == df["page_created_timestamp"])
    )

    snapshot = df.loc[df["is_wv_created_same_timestamp"]].copy()

    snapshot = snapshot[
        [
            "page_id",
            "page_title",
            "wv_edited",
            "created_date",
            "created_month",
            "page_created_timestamp",
            "initial_wv_edit_timestamp",
            "is_wv_created_same_timestamp",
            "en_exists_at_creation",
            "en_page_id",
            "en_page_creation_timestamp",
        ]
    ].copy()

    if snapshot["page_id"].duplicated().any():
        raise ValueError("Snapshot has duplicate page_id rows.")

    summary = {
        "raw_total_pages": int(raw_n),
        "after_namespace0_nonredirect_created_after_filter_pages": int(after_population_filter_n),
        "wv_created_same_timestamp_pages": int(len(snapshot)),
        "wv_created_same_timestamp_share_after_filter": (
            float(len(snapshot) / after_population_filter_n)
            if after_population_filter_n > 0 else 0.0
        ),
        "en_exists_at_creation_pages": int(snapshot["en_exists_at_creation"].sum()),
        "en_exists_at_creation_share": (
            float(snapshot["en_exists_at_creation"].mean())
            if len(snapshot) > 0 else 0.0
        ),
    }

    return snapshot, summary


def merge_topic_features(snapshot: pd.DataFrame, topic_features_path: Path) -> pd.DataFrame:
    topic_df = pd.read_parquet(topic_features_path)

    require_columns(topic_df, TOPIC_COLS, "topic_df")

    logging.info("")
    logging.info("=== Topic table ===")
    logging.info("topic rows: %s", f"{len(topic_df):,}")
    logging.info("topic unique page_ids: %s", f"{topic_df['page_id'].nunique():,}")

    topic_df = topic_df[TOPIC_COLS].copy()

    before = len(topic_df)
    topic_df = topic_df.drop_duplicates("page_id")
    after = len(topic_df)

    logging.info("")
    logging.info("=== Topic deduplication ===")
    logging.info("before: %s", f"{before:,}")
    logging.info("after : %s", f"{after:,}")

    merged = snapshot.merge(
        topic_df,
        on="page_id",
        how="left",
        validate="1:1",
    )

    logging.info("")
    logging.info("=== Topic merge sanity check ===")
    logging.info("merged rows: %s", f"{len(merged):,}")
    logging.info("merged unique page_ids: %s", f"{merged['page_id'].nunique():,}")

    logging.info("")
    logging.info("=== Topic missingness ===")
    for col in TOPIC_COLS[1:]:
        logging.info("%s missing_share=%.4f", col, merged[col].isna().mean())

    logging.info("")
    logging.info("=== Top macro topic distribution ===")
    dist = (
        merged["top_macro_topic"]
        .value_counts(dropna=False)
        .rename_axis("top_macro_topic")
        .reset_index(name="n_rows")
    )
    dist["share"] = dist["n_rows"] / len(merged)
    logging.info("\n%s", dist.to_string(index=False))

    return merged


def log_snapshot_summary(snapshot: pd.DataFrame, summary: dict) -> None:
    logging.info("")
    logging.info("=== Summary ===")
    for k, v in summary.items():
        if isinstance(v, float):
            logging.info("%s: %.6f", k, v)
        else:
            logging.info("%s: %s", k, f"{v:,}")

    logging.info("")
    logging.info("=== Created month distribution ===")
    logging.info("\n%s", snapshot["created_month"].value_counts().sort_index().to_string())

    logging.info("")
    logging.info("=== en_exists_at_creation ===")
    logging.info("\n%s", snapshot["en_exists_at_creation"].value_counts(dropna=False).to_string())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build WV-created pages dataset using strict same-timestamp definition."
    )

    parser.add_argument("--page-attr-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, required=True)

    parser.add_argument(
        "--topic-features-path",
        type=Path,
        default=None,
        help="Optional path to topic feature parquet.",
    )

    parser.add_argument(
        "--output-with-topics-path",
        type=Path,
        default=None,
        help="Optional path to save topic-merged output parquet.",
    )

    parser.add_argument(
        "--min-created-date",
        type=str,
        default="2025-04-01",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_logger(args.log_path)

    logging.info("Loading page attributes from: %s", args.page_attr_path)
    pages = pd.read_parquet(args.page_attr_path)

    snapshot, summary = build_wv_created_pages(
        pages=pages,
        min_created_date=args.min_created_date,
    )

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.to_parquet(args.output_path, index=False)

    logging.info("")
    logging.info("Saved WV-created snapshot to: %s", args.output_path)
    logging.info("Snapshot shape: %s rows x %s cols", f"{len(snapshot):,}", snapshot.shape[1])
    logging.info("Columns: %s", list(snapshot.columns))

    log_snapshot_summary(snapshot, summary)

    if args.topic_features_path is not None:
        if args.output_with_topics_path is None:
            raise ValueError(
                "--output-with-topics-path is required when --topic-features-path is provided."
            )

        merged = merge_topic_features(
            snapshot=snapshot,
            topic_features_path=args.topic_features_path,
        )

        args.output_with_topics_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(args.output_with_topics_path, index=False)

        logging.info("")
        logging.info("Saved topic-merged WV-created snapshot to: %s", args.output_with_topics_path)
        logging.info("Merged shape: %s rows x %s cols", f"{len(merged):,}", merged.shape[1])


if __name__ == "__main__":
    main()