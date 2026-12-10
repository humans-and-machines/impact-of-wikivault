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


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in [".parquet", ".pq"]:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def extract_scores(resp_json):
    """
    Robustly extract topic scores from Lift Wing outlink-topic-model response.
    """

    # 1) Common: {"score": {"probability": {...}}}
    score = resp_json.get("score")
    if isinstance(score, dict):
        for key in ["probability", "scores", "prediction"]:
            obj = score.get(key)
            if isinstance(obj, dict):
                numeric = {
                    k: float(v)
                    for k, v in obj.items()
                    if isinstance(v, (int, float))
                }
                if numeric:
                    return numeric

    # 2) Common: {"prediction": {"results": [{"topic": ..., "score": ...}]}}
    pred = resp_json.get("prediction")
    if isinstance(pred, dict):
        for key in ["probability", "scores"]:
            obj = pred.get(key)
            if isinstance(obj, dict):
                numeric = {
                    k: float(v)
                    for k, v in obj.items()
                    if isinstance(v, (int, float))
                }
                if numeric:
                    return numeric

        results = pred.get("results")
        if isinstance(results, list):
            out = {}
            for item in results:
                if not isinstance(item, dict):
                    continue

                topic = (
                    item.get("topic")
                    or item.get("label")
                    or item.get("name")
                    or item.get("class")
                )
                score_val = (
                    item.get("score")
                    or item.get("probability")
                    or item.get("prob")
                )

                if topic is not None and isinstance(score_val, (int, float)):
                    out[str(topic)] = float(score_val)

            if out:
                return out

        numeric = {
            k: float(v)
            for k, v in pred.items()
            if isinstance(v, (int, float))
        }
        if numeric:
            return numeric

    # 3) Common: {"scores": {...}}
    scores = resp_json.get("scores")
    if isinstance(scores, dict):
        numeric = {
            k: float(v)
            for k, v in scores.items()
            if isinstance(v, (int, float))
        }
        if numeric:
            return numeric

    # 4) Fallback: recursively find largest numeric dict
    candidates = []

    def walk(x):
        if isinstance(x, dict):
            numeric = {
                k: float(v)
                for k, v in x.items()
                if isinstance(v, (int, float))
            }
            if len(numeric) >= 5:
                candidates.append(numeric)

            for v in x.values():
                walk(v)

        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(resp_json)

    if candidates:
        return max(candidates, key=len)

    return {}

def predict_topics(
    page_id: int,
    lang: str,
    session: requests.Session,
    user_agent: str | None = None,
    threshold: float = 0.0,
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

                # DEBUG: inspect raw response for a few pages
                # if int(page_id) in [26, 273]:
                #     print(json.dumps(js, ensure_ascii=False, indent=2)[:4000])

                scores = extract_scores(js)
                return scores, None

            last_error = f"HTTP {r.status_code}: {r.text[:300]}"

            if r.status_code in {429, 500, 502, 503, 504}:
                time.sleep(2**attempt)
                continue

            return {}, last_error

        except Exception as e:
            last_error = repr(e)
            time.sleep(2**attempt)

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


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--page-attributes", required=True)
    parser.add_argument("--treated-snapshot", required=True)
    parser.add_argument("--outdir", required=True)

    parser.add_argument("--lang", default="ko")
    parser.add_argument("--user-agent", default=None)
    parser.add_argument("--threshold", type=float, default=0.0)
    parser.add_argument("--sleep", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)

    parser.add_argument(
        "--include-wv-pages",
        action="store_true",
        help="If set, keep WV-touched pages in the potential pool. Default excludes WV pages.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    page_attrs = read_table(Path(args.page_attributes))
    treated = read_table(Path(args.treated_snapshot))

    # ------------------------------------------------------------------
    # 1. Build treated strata from treated_event_snapshot_pre4.parquet
    # ------------------------------------------------------------------

    treated = treated.copy()

    if "created_month" not in treated.columns:
        if "page_created_timestamp" not in treated.columns:
            raise ValueError(
                "treated snapshot needs either created_month or page_created_timestamp"
            )

        treated["created_month"] = (
            pd.to_datetime(treated["page_created_timestamp"], utc=True)
            .dt.to_period("M")
            .astype(str)
        )
    else:
        treated["created_month"] = treated["created_month"].astype(str)

    if "has_en_page" in treated.columns:
      treated["has_en_page"] = treated["has_en_page"].astype(int)

    elif "en_exists_at_creation" in treated.columns:
        treated["has_en_page"] = treated["en_exists_at_creation"].fillna(False).astype(bool).astype(int)

    elif "en_page_id" in treated.columns:
        treated["has_en_page"] = treated["en_page_id"].notna().astype(int)

    else:
        raise ValueError(
            "treated snapshot needs one of has_en_page, en_exists_at_creation, or en_page_id"
        )

    treated_strata = (
        treated[["created_month", "has_en_page"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    logging.info("Treated rows: %s", len(treated))
    logging.info("Treated strata: %s", len(treated_strata))

    # ------------------------------------------------------------------
    # 2. Build potential pool from page_attributes
    # ------------------------------------------------------------------

    pool = page_attrs.copy()

    pool = pool[pool["page_namespace"] == 0].copy()

    if "page_is_redirect" in pool.columns:
        pool = pool[~pool["page_is_redirect"].fillna(False).astype(bool)].copy()

    pool["created_month"] = (
        pd.to_datetime(pool["page_created_timestamp"], utc=True)
        .dt.to_period("M")
        .astype(str)
    )

    pool["page_created_timestamp_dt"] = pd.to_datetime(
        pool["page_created_timestamp"], utc=True
    )

    pool["en_page_creation_timestamp_dt"] = pd.to_datetime(
        pool["en_page_creation_timestamp"], utc=True
    )

    pool["has_en_page"] = (
        pool["en_page_creation_timestamp_dt"].notna()
        & (pool["en_page_creation_timestamp_dt"] <= pool["page_created_timestamp_dt"])
    ).astype(int)

    pool["has_wv_edit"] = (
        pool["initial_wv_edit_timestamp"].notna()
        | pool["wv_edited"].fillna(False).astype(bool)
    )

    potential_pool = pool.merge(
        treated_strata,
        on=["created_month", "has_en_page"],
        how="inner",
    )

    if not args.include_wv_pages:
        potential_pool = potential_pool[~potential_pool["has_wv_edit"]].copy()

    potential_pool = potential_pool.drop_duplicates("page_id").sort_values("page_id")

    if args.limit is not None:
        potential_pool = potential_pool.head(args.limit).copy()

    logging.info("Potential pool pages: %s", len(potential_pool))

    potential_pool_path = outdir / "potential_pool_pages.parquet"
    potential_pool.to_parquet(potential_pool_path, index=False)
    logging.info("Saved %s", potential_pool_path)

    # ------------------------------------------------------------------
    # 3. Topic API labeling with cache
    # ------------------------------------------------------------------

    cache_path = outdir / "topic_api_cache.jsonl"
    cached: dict[int, dict[str, Any]] = {}

    if cache_path.exists():
        with cache_path.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                cached[int(row["page_id"])] = row

        logging.info("Loaded cached topic rows: %s", len(cached))

    session = requests.Session()

    page_ids = potential_pool["page_id"].astype(int).tolist()

    if args.num_shards > 1:
        page_ids = [
            pid for i, pid in enumerate(page_ids)
            if i % args.num_shards == args.shard_id
        ]

    logging.info(
        "Shard %s/%s pages to score: %s",
        args.shard_id,
        args.num_shards,
        len(page_ids),
    )

    with cache_path.open("a", encoding="utf-8") as f:
        for page_id in tqdm(page_ids, desc="Scoring topics"):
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

    # ------------------------------------------------------------------
    # 4. Build topic long + page-level topic features
    # ------------------------------------------------------------------

    topic_rows = []
    page_topic_rows = []

    for page_id in page_ids:
        row = cached.get(int(page_id), {})
        scores = row.get("scores", {}) or {}

        if scores:
            top_topic = max(scores, key=scores.get)
            top_topic_score = scores[top_topic]
        else:
            top_topic = None
            top_topic_score = None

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

        for col in ["STEM", "Culture", "Geography", "History_and_Society"]:
            if col not in macro_scores.columns:
                macro_scores[col] = 0.0

        macro_cols = ["STEM", "Culture", "Geography", "History_and_Society"]

        macro_scores["top_macro_topic"] = macro_scores[macro_cols].idxmax(axis=1)
        macro_scores["top_macro_score"] = macro_scores[macro_cols].max(axis=1)

        page_topics = page_topics.merge(
            macro_scores[
                [
                    "page_id",
                    "STEM",
                    "Culture",
                    "Geography",
                    "History_and_Society",
                    "top_macro_topic",
                    "top_macro_score",
                ]
            ],
            on="page_id",
            how="left",
        )
    else:
        for col in [
            "STEM",
            "Culture",
            "Geography",
            "History_and_Society",
            "top_macro_topic",
            "top_macro_score",
        ]:
            page_topics[col] = pd.NA

    # ------------------------------------------------------------------
    # 5. Final feature table
    # ------------------------------------------------------------------

    feature_table = potential_pool.merge(page_topics, on="page_id", how="left")

    feature_path = outdir / "potential_pool_topic_feature_table.parquet"
    topic_long_path = outdir / "potential_pool_topic_long.parquet"

    feature_table.to_parquet(feature_path, index=False)
    topic_long.to_parquet(topic_long_path, index=False)

    # ------------------------------------------------------------------
    # 6. Summaries
    # ------------------------------------------------------------------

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

    if len(topic_long) > 0:
        fine_summary = (
            topic_long.groupby("topic")
            .agg(
                pages_with_topic=("page_id", "nunique"),
                mean_score=("score", "mean"),
                median_score=("score", "median"),
            )
            .reset_index()
            .sort_values(["mean_score", "pages_with_topic"], ascending=False)
        )
    else:
        fine_summary = pd.DataFrame()

    coverage.to_csv(outdir / "topic_coverage_summary.csv", index=False)
    macro_summary.to_csv(outdir / "macro_topic_summary.csv", index=False)
    fine_summary.to_csv(outdir / "fine_topic_summary.csv", index=False)

    print("\n=== Coverage ===")
    print(coverage.to_string(index=False))

    print("\n=== Top macro topic summary ===")
    print(macro_summary.to_string(index=False))

    print("\n=== Top fine-grained topic summary ===")
    print(fine_summary.head(30).to_string(index=False))

    print("\nSaved files:")
    print(feature_path)
    print(topic_long_path)
    print(outdir / "topic_coverage_summary.csv")
    print(outdir / "macro_topic_summary.csv")
    print(outdir / "fine_topic_summary.csv")


if __name__ == "__main__":
    main()