#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from tqdm import tqdm


ENDPOINT = "https://api.wikimedia.org/service/lw/inference/v1/models/outlink-topic-model:predict"

MACRO_COLS = [
    "STEM",
    "Culture",
    "Geography",
    "History_and_Society",
]

KEEP_COLS = [
    "page_id",
    "page_title",
    "created_date",
    "created_week",
    "created_month",
    "page_created_timestamp",
    "en_exists_at_creation",
    "en_page_id",
    "en_page_creation_timestamp",
    "STEM",
    "Culture",
    "Geography",
    "History_and_Society",
    "top_macro_topic",
    "top_macro_score",
    "topic_api_ok",
    "topic_error",
]


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def extract_scores(resp_json):
    scores = resp_json.get("scores")
    if isinstance(scores, dict):
        out = {k: float(v) for k, v in scores.items() if isinstance(v, (int, float))}
        if out:
            return out

    pred = resp_json.get("prediction")
    if isinstance(pred, dict):
        results = pred.get("results")
        if isinstance(results, list):
            out = {}
            for item in results:
                if not isinstance(item, dict):
                    continue
                topic = item.get("topic")
                score = item.get("score")
                if topic is not None and isinstance(score, (int, float)):
                    out[str(topic)] = float(score)
            if out:
                return out

        for key in ["probability", "scores"]:
            obj = pred.get(key)
            if isinstance(obj, dict):
                out = {k: float(v) for k, v in obj.items() if isinstance(v, (int, float))}
                if out:
                    return out

    score = resp_json.get("score")
    if isinstance(score, dict):
        for key in ["probability", "scores", "prediction"]:
            obj = score.get(key)
            if isinstance(obj, dict):
                out = {k: float(v) for k, v in obj.items() if isinstance(v, (int, float))}
                if out:
                    return out

    return {}


def predict_topics(
    page_id: int,
    lang: str,
    session: requests.Session,
    user_agent: str | None,
    threshold: float,
    max_retries: int = 5,
) -> tuple[dict[str, float], str | None]:
    payload = {
        "page_id": int(page_id),
        "lang": lang,
        "threshold": threshold,
    }

    headers = {}
    if user_agent:
        headers = {
            "User-Agent": user_agent,
            "Api-User-Agent": user_agent,
            "Content-type": "application/json",
        }

    last_error = None

    for attempt in range(max_retries):
        try:
            r = session.post(
                ENDPOINT,
                headers=headers,
                data=json.dumps(payload),
                timeout=30,
            )

            if r.status_code == 200:
                js = r.json()
                scores = extract_scores(js)

                if scores:
                    return scores, None

                return {}, "EMPTY_SCORES_RAW: " + json.dumps(js, ensure_ascii=False)[:1000]

            last_error = f"HTTP {r.status_code}: {r.text[:300]}"

            if r.status_code in {429, 500, 502, 503, 504}:
                time.sleep(2 ** attempt)
                continue

            return {}, last_error

        except Exception as e:
            last_error = repr(e)
            time.sleep(2 ** attempt)

    return {}, last_error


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


def build_control_pages(
    page_attrs: pd.DataFrame,
    min_created_date: str,
    wv_filter_logic: str,
) -> pd.DataFrame:
    required = [
        "page_id",
        "page_title",
        "page_namespace",
        "page_is_redirect",
        "page_created_timestamp",
        "initial_wv_edit_timestamp",
        "wv_edited",
        "en_page_id",
        "en_page_creation_timestamp",
    ]
    missing = [c for c in required if c not in page_attrs.columns]
    if missing:
        raise ValueError(f"page_attrs missing required columns: {missing}")

    pages = page_attrs.copy()

    pages["page_created_timestamp"] = pd.to_datetime(
        pages["page_created_timestamp"], utc=True, errors="coerce"
    )
    pages["initial_wv_edit_timestamp"] = pd.to_datetime(
        pages["initial_wv_edit_timestamp"], utc=True, errors="coerce"
    )
    pages["en_page_creation_timestamp"] = pd.to_datetime(
        pages["en_page_creation_timestamp"], utc=True, errors="coerce"
    )

    min_created_ts = pd.Timestamp(min_created_date, tz="UTC")

    pages = pages[
        (pages["page_namespace"] == 0)
        & (~pages["page_is_redirect"].fillna(False).astype(bool))
        & pages["page_created_timestamp"].notna()
        & (pages["page_created_timestamp"] >= min_created_ts)
    ].copy()

    no_initial_wv_timestamp = pages["initial_wv_edit_timestamp"].isna()
    not_wv_edited = ~pages["wv_edited"].fillna(False).astype(bool)

    if wv_filter_logic == "and":
        control_pages = pages[no_initial_wv_timestamp & not_wv_edited].copy()
    elif wv_filter_logic == "or":
        control_pages = pages[no_initial_wv_timestamp | not_wv_edited].copy()
    else:
        raise ValueError("wv_filter_logic must be either 'and' or 'or'.")

    control_pages = (
        control_pages
        .drop_duplicates("page_id")
        .sort_values("page_id")
        .copy()
    )

    control_pages["created_date"] = control_pages["page_created_timestamp"].dt.date
    control_pages["created_month"] = (
        control_pages["page_created_timestamp"].dt.to_period("M").astype(str)
    )
    control_pages["created_week"] = (
        control_pages["page_created_timestamp"]
        .dt.to_period("W-MON")
        .dt.start_time
        .dt.date
    )

    control_pages["en_exists_at_creation"] = (
        control_pages["en_page_id"].notna()
        & control_pages["en_page_creation_timestamp"].notna()
        & (control_pages["en_page_creation_timestamp"] <= control_pages["page_created_timestamp"])
    )

    return control_pages


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--page-attributes", required=True)
    parser.add_argument("--outdir", required=True)

    parser.add_argument("--lang", default="ko")
    parser.add_argument("--user-agent", default=None)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)

    parser.add_argument("--min-created-date", default="2025-04-01")
    parser.add_argument("--wv-filter-logic", choices=["and", "or"], default="and")

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    page_attrs = read_table(Path(args.page_attributes))

    control_pages = build_control_pages(
        page_attrs=page_attrs,
        min_created_date=args.min_created_date,
        wv_filter_logic=args.wv_filter_logic,
    )

    if args.limit is not None:
        control_pages = control_pages.head(args.limit).copy()

    all_page_ids = control_pages["page_id"].astype(int).tolist()

    if args.num_shards > 1:
        page_ids = [
            pid for idx, pid in enumerate(all_page_ids)
            if idx % args.num_shards == args.shard_id
        ]
        control_pages_shard = control_pages[
            control_pages["page_id"].isin(page_ids)
        ].copy()
    else:
        page_ids = all_page_ids
        control_pages_shard = control_pages.copy()

    logging.info("Total control pages before shard: %s", f"{len(control_pages):,}")
    logging.info("Shard %s/%s pages: %s", args.shard_id, args.num_shards, f"{len(page_ids):,}")

    control_pages_shard.to_parquet(outdir / "control_pages.parquet", index=False)

    cache_path = outdir / "topic_api_cache.jsonl"
    cached: dict[int, dict[str, Any]] = {}

    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cached[int(row["page_id"])] = row
        logging.info("Loaded cached topic rows: %s", f"{len(cached):,}")

    session = requests.Session()

    with cache_path.open("a", encoding="utf-8") as f:
        for page_id in tqdm(page_ids, desc="Scoring control page topics"):
            if page_id in cached:
                continue

            scores, error = predict_topics(
                page_id=page_id,
                lang=args.lang,
                session=session,
                user_agent=args.user_agent,
                threshold=args.threshold,
            )

            row = {
                "page_id": int(page_id),
                "ok": bool(scores),
                "n_topics": len(scores),
                "scores": scores,
                "error": error,
            }

            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            cached[int(page_id)] = row

            if args.sleep > 0:
                time.sleep(args.sleep)

    topic_rows = []
    page_topic_rows = []

    for page_id in page_ids:
        row = cached.get(int(page_id), {})
        scores = row.get("scores", {}) or {}

        top_topic = max(scores, key=scores.get) if scores else None
        top_topic_score = scores[top_topic] if scores else None

        page_topic_rows.append(
            {
                "page_id": int(page_id),
                "topic_api_ok": bool(scores),
                "n_predicted_topics": len(scores),
                "top_topic": top_topic,
                "top_topic_score": top_topic_score,
                "topic_error": row.get("error"),
            }
        )

        for topic, score in scores.items():
            topic_rows.append(
                {
                    "page_id": int(page_id),
                    "topic": topic,
                    "score": float(score),
                    "macro_topic": get_macro(topic),
                }
            )

    page_topics = pd.DataFrame(page_topic_rows)
    topic_long = pd.DataFrame(topic_rows)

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

    feature_table = control_pages_shard.merge(
        page_topics,
        on="page_id",
        how="left",
    )

    for col in KEEP_COLS:
        if col not in feature_table.columns:
            feature_table[col] = pd.NA

    feature_table = feature_table[KEEP_COLS].copy()

    feature_table.to_parquet(
        outdir / "control_page_topic_feature_table.parquet",
        index=False,
    )

    topic_long.to_parquet(
        outdir / "control_page_topic_long.parquet",
        index=False,
    )

    coverage = (
        feature_table["topic_api_ok"]
        .value_counts(dropna=False)
        .rename_axis("topic_api_ok")
        .reset_index(name="n_pages")
    )
    coverage["share"] = coverage["n_pages"] / len(feature_table)

    macro_summary = (
        feature_table.groupby("top_macro_topic", dropna=False)
        .agg(
            n_pages=("page_id", "nunique"),
            mean_top_macro_score=("top_macro_score", "mean"),
            median_top_macro_score=("top_macro_score", "median"),
        )
        .reset_index()
        .sort_values("n_pages", ascending=False)
    )
    macro_summary["share_pages"] = macro_summary["n_pages"] / len(feature_table)

    coverage.to_csv(outdir / "topic_coverage_summary.csv", index=False)
    macro_summary.to_csv(outdir / "macro_topic_summary.csv", index=False)

    print("\n=== Coverage ===")
    print(coverage.to_string(index=False))

    print("\n=== Top macro topic summary ===")
    print(macro_summary.to_string(index=False))

    print("\nSaved files:")
    print(outdir / "control_pages.parquet")
    print(outdir / "control_page_topic_feature_table.parquet")
    print(outdir / "control_page_topic_long.parquet")


if __name__ == "__main__":
    main()