#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


MACRO_COLS = ["STEM", "Culture", "Geography", "History_and_Society"]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def get_macro(topic: str) -> str | None:
    if topic.startswith("STEM."):
        return "STEM"
    if topic.startswith("Culture."):
        return "Culture"
    if topic.startswith("Geography."):
        return "Geography"
    if topic.startswith("History_and_Society."):
        return "History_and_Society"
    return None


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--base-pages",
        required=True,
        help="Original page-level table to merge topics onto. Example: one shard's potential_pool_pages.parquet or WV pages table.",
    )

    parser.add_argument(
        "--cache-glob",
        required=True,
        help="Glob pattern for shard topic_api_cache.jsonl files.",
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output page-level topic feature table parquet.",
    )

    parser.add_argument(
        "--output-long",
        default=None,
        help="Optional output long topic table parquet.",
    )

    args = parser.parse_args()

    base_pages = read_table(Path(args.base_pages)).drop_duplicates("page_id").copy()

    cache_paths = sorted(Path(".").glob(args.cache_glob))

    if not cache_paths:
        raise ValueError(f"No cache files matched: {args.cache_glob}")

    print("\n=== Cache files ===")
    for p in cache_paths:
        print(p)

    page_topic_rows = []
    topic_long_rows = []

    seen = set()
    duplicate_cache_rows = 0

    for path in cache_paths:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                row = json.loads(line)
                page_id = int(row["page_id"])

                if page_id in seen:
                    duplicate_cache_rows += 1
                    continue

                seen.add(page_id)

                scores = row.get("scores", {}) or {}
                ok = bool(row.get("ok", False)) and bool(scores)

                if scores:
                    top_topic = max(scores, key=scores.get)
                    top_topic_score = float(scores[top_topic])
                else:
                    top_topic = None
                    top_topic_score = None

                page_topic_rows.append(
                    {
                        "page_id": page_id,
                        "topic_api_ok": ok,
                        "n_predicted_topics": len(scores),
                        "top_topic": top_topic,
                        "top_topic_score": top_topic_score,
                        "topic_error": row.get("error"),
                    }
                )

                for topic, score in scores.items():
                    macro = get_macro(topic)
                    topic_long_rows.append(
                        {
                            "page_id": page_id,
                            "topic": topic,
                            "score": float(score),
                            "macro_topic": macro,
                        }
                    )

    print("\n=== Cache summary ===")
    print(f"unique cached page_ids: {len(seen):,}")
    print(f"duplicate cache rows skipped: {duplicate_cache_rows:,}")

    page_topics = pd.DataFrame(page_topic_rows)
    topic_long = pd.DataFrame(topic_long_rows)

    if len(topic_long) > 0:
        macro_scores = (
            topic_long.dropna(subset=["macro_topic"])
            .groupby(["page_id", "macro_topic"], as_index=False)["score"]
            .sum()
            .pivot(index="page_id", columns="macro_topic", values="score")
            .fillna(0)
            .reset_index()
        )

        for col in MACRO_COLS:
            if col not in macro_scores.columns:
                macro_scores[col] = 0.0

        macro_scores["top_macro_topic"] = macro_scores[MACRO_COLS].idxmax(axis=1)
        macro_scores["top_macro_score"] = macro_scores[MACRO_COLS].max(axis=1)

        page_topics = page_topics.merge(
            macro_scores[
                ["page_id"] + MACRO_COLS + ["top_macro_topic", "top_macro_score"]
            ],
            on="page_id",
            how="left",
        )
    else:
        for col in MACRO_COLS + ["top_macro_topic", "top_macro_score"]:
            page_topics[col] = pd.NA

    feature_table = base_pages.merge(page_topics, on="page_id", how="left")

    print("\n=== Final feature table sanity check ===")
    print(f"rows: {len(feature_table):,}")
    print(f"unique page_ids: {feature_table['page_id'].nunique():,}")
    print(f"duplicates: {len(feature_table) - feature_table['page_id'].nunique():,}")

    if "topic_api_ok" in feature_table.columns:
        coverage = (
            feature_table["topic_api_ok"]
            .value_counts(dropna=False)
            .rename_axis("topic_api_ok")
            .reset_index(name="n_pages")
        )
        coverage["share"] = coverage["n_pages"] / len(feature_table)
        print("\n=== Topic coverage ===")
        print(coverage.to_string(index=False))

    print("\n=== Macro missingness ===")
    for col in MACRO_COLS:
        print(f"{col:<25} {feature_table[col].isna().mean():.6f}")

    print("\n=== Top macro distribution ===")
    if "top_macro_topic" in feature_table.columns:
        dist = (
            feature_table["top_macro_topic"]
            .value_counts(dropna=False)
            .rename_axis("top_macro_topic")
            .reset_index(name="n_pages")
        )
        dist["share"] = dist["n_pages"] / len(feature_table)
        print(dist.to_string(index=False))

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    feature_table.to_parquet(output, index=False)

    print("\nSaved feature table:")
    print(output)

    if args.output_long:
        output_long = Path(args.output_long)
        output_long.parent.mkdir(parents=True, exist_ok=True)
        topic_long.to_parquet(output_long, index=False)
        print("\nSaved long topic table:")
        print(output_long)


if __name__ == "__main__":
    main()