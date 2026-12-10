#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build conservative multi-label topic map for Korean Wikipedia categories.

Inputs:
- page_cat parquet/csv with columns:
    page_id, category
  OR category frequency parquet/csv with:
    category, n_pages

Output:
- category_topic_map_hybrid.parquet
- category_topic_map_hybrid.csv
- checkpoints during LLM labeling

Design:
1. Regex labels obvious categories.
2. LLM labels high-frequency unlabeled / ambiguous categories.
3. Conservative confidence threshold.
4. Ambiguous categories fall back to Other.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import AzureOpenAI


LABELS = [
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
    "Maintenance",
    "Other",
]

TOPICAL_LABELS = [x for x in LABELS if x not in ["Maintenance", "Other"]]

CONFIDENCE_THRESHOLD = 0.70


MAINTENANCE_PATTERNS = [
    r"위키백과", r"문서", r"분류", r"토막글", r"정비",
    r"출처", r"인용", r"깨진 링크", r"확인이 필요한",
    r"동음이의어", r"넘겨주기",
    r"위키데이터", r"좌표", r"공식 웹사이트",
    r"twitter", r"트위터",
    r"인증표", r"둘러보기", r"유저박스", r"사용자",
    r"정리가 필요한", r"정리 필요",
    r"보존된 삭제", r"잠재적 문제",
    r"기계 번역", r"스타일 변환",
    r"삭제 신청", r"차단", r"계정",
    r"template", r"stub", r"cleanup", r"maintenance",
]


TOPIC_PATTERNS = {
    "People": [
        r"출생", r"사망", r"생년", r"몰년", r"생몰년",
        r"생존 인물", r"인물", r"사람", r"출신",
        r"정치인", r"대통령", r"총리", r"주지사", r"국회의원",
        r"배우", r"가수", r"연예인", r"아이돌",
        r"작가", r"시인", r"소설가",
        r"학자", r"교수", r"연구자",
        r"운동 선수", r"선수", r"투수", r"외야수", r"내야수",
        r"감독", r"코치",
        r"수상자", r"회원", r"동문",
        r"급제자", r"관료", r"독립운동가",
        r"문신", r"당원",
    ],
    "Place": [
        r"도시", r"국가", r"나라", r"지역", r"지리",
        r"행정 구역", r"특별시", r"광역시",
        r"강", r"산", r"섬", r"호수", r"지형",
        r"지방", r"영토", r"대륙", r"시정촌",
    ],
    "History": [
        r"역사", r"시대", r"전쟁", r"전투",
        r"왕조", r"제국", r"군주",
        r"독립운동", r"혁명", 
        r"조선", r"고려", r"삼국", r"전한", r"후한",
    ],
    "Science": [
        r"과학", r"물리", r"화학", r"생물", r"수학",
        r"의학", r"천문", r"지질", r"생태",
        r"생물종", r"동물", r"식물",
        r"iucn", r"적색 목록",
        r"천체", r"별", r"행성",
        r"정수",
    ],
    "Technology": [
        r"기술", r"공학", r"컴퓨터", r"소프트웨어",
        r"인터넷", r"전자", r"프로그래밍",
        r"인공지능", r"장치", r"기계",
        r"안드로이드", r"자동차", r"시스템",
    ],
    "Culture": [
        r"문화", r"문학", r"예술", r"미술",
        r"음악", r"노래", r"음반",
        r"영화", r"드라마", r"방송", r"텔레비전",
        r"애니", r"애니메이션", r"만화",
        r"게임", r"언어", r"문자",
        r"그래미",
    ],
    "Politics_Law": [
        r"정치", r"정부", r"국회", r"의회",
        r"선거", r"정당", r"당원",
        r"외교", r"국제 관계",
        r"법률", r"헌법", r"형사", r"민사",
    ],
    "Sports": [
        r"스포츠", r"운동",
        r"축구", r"야구", r"농구", r"배구",
        r"올림픽", r"kbo", r"mlb", r"리그",
        r"투수", r"외야수", r"내야수",
        r"구단", r"팀",
    ],
    "Economy_Business": [
        r"기업", r"회사", r"상장", r"증권",
        r"거래소", r"시장", r"산업", r"경제",
        r"은행", r"금융", r"브랜드", r"재벌",
    ],
    "Education": [
        r"학교", r"초등학교", r"중학교", r"고등학교",
        r"대학교", r"대학", r"교육",
        r"동문", r"학과", r"학부",
    ],
    "Transport": [
        r"철도", r"철도역", r"도로", r"고속도로",
        r"공항", r"항공", r"버스", r"지하철", r"교통",
    ],
    "Religion": [
        r"종교", r"불교", r"기독교", r"천주교",
        r"이슬람", r"힌두", r"교회", r"사찰", r"성당", r"신학",
    ],
    "Organization": [
        r"단체", r"협회", r"연합", r"기관", r"조직",
        r"위원회", r"재단", r"클럽",
    ],
}


SYSTEM_PROMPT = f"""
You are conservatively classifying Korean Wikipedia category names into a fixed multi-label taxonomy.

Allowed labels:
{LABELS}

Core principle:
Precision is more important than recall.
Only assign a topical label when the category name itself provides clear evidence.
If the category is ambiguous, obscure, overly broad, administrative, or requires outside knowledge, return ["Other"].
It is better to return ["Other"] than to guess incorrectly.

Maintenance rule:
Return ["Maintenance"] for Wikipedia-internal, cleanup, citation, Wikidata, template, userbox, navbox, tracking, disambiguation, blocked account, machine translation, quality-assessment, style, coordinate, or administrative categories.

Rules:
- Multi-label is allowed, but only when each label is clearly supported.
- Use only labels from the allowed list.
- Do not translate category names.
- Do not infer too much from a country/place adjective alone.
- Do not use outside knowledge beyond ordinary interpretation of the category name.
- If confidence would be below 0.70 for any topical interpretation, return ["Other"].
- If a category is about people from a place, use People and Place.
- If a category is about politicians, use People and Politics_Law.
- If a category is about athletes/players, use People and Sports.
- If a category is about alumni, use People and Education.
- If a category is about companies, use Economy_Business and often Organization.
- If a category is about religious concepts or religious groups, use Religion.
- If a category is about biological species, astronomy, mathematics, medicine, or IUCN statuses, use Science.
- Output only valid JSON.
"""


USER_PROMPT_TEMPLATE = """
Classify these Korean Wikipedia categories.

Output JSON format:
{{
  "results": [
    {{
      "category": "...",
      "labels": ["..."],
      "confidence": 0.0,
      "reason": "brief reason"
    }}
  ]
}}

Categories:
{categories_json}
"""


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported input type: {path}")


def normalize_category(x: Any) -> str:
    if pd.isna(x):
        return ""
    return str(x).replace("_", " ").lower().strip()


def match_any(text: str, patterns: list[str]) -> bool:
    return any(re.search(p, text) for p in patterns)


def regex_labels(category: str) -> list[str]:
    labels = []

    if match_any(category, MAINTENANCE_PATTERNS):
        labels.append("Maintenance")

    for label, patterns in TOPIC_PATTERNS.items():
        if match_any(category, patterns):
            labels.append(label)

    # If Maintenance and topical labels both appear, keep both for audit,
    # but final page topic aggregation can downweight or ignore Maintenance.
    if not labels:
        labels = ["Other"]

    return sorted(set(labels), key=labels.index)


def get_azure_client() -> AzureOpenAI:
    load_dotenv()

    api_key = os.getenv("AZURE_OPENAI_KEY")
    azure_endpoint = os.getenv("AZURE_ENDPOINT")

    if not api_key:
        raise RuntimeError("AZURE_OPENAI_KEY not found in environment")
    if not azure_endpoint:
        raise RuntimeError("AZURE_ENDPOINT not found in environment")

    return AzureOpenAI(
        api_version="2024-12-01-preview",
        azure_endpoint=azure_endpoint,
        api_key=api_key,
    )


def clean_labels(labels: Any, confidence: float) -> list[str]:
    if not isinstance(labels, list):
        labels = []

    labels = [str(x) for x in labels if str(x) in LABELS]

    if confidence < CONFIDENCE_THRESHOLD:
        return ["Other"]

    if not labels:
        return ["Other"]

    if "Other" in labels and len(labels) > 1:
        labels = [x for x in labels if x != "Other"]

    return sorted(set(labels), key=labels.index)


def classify_batch_llm(
    client: AzureOpenAI,
    categories: list[str],
    model: str,
    max_retries: int = 3,
) -> list[dict[str, Any]]:
    prompt = USER_PROMPT_TEMPLATE.format(
        categories_json=json.dumps(categories, ensure_ascii=False)
    )

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
            )

            text = response.choices[0].message.content or "{}"
            data = json.loads(text)
            results = data.get("results", [])

            by_category = {}
            for r in results:
                category = normalize_category(r.get("category", ""))
                confidence = float(r.get("confidence", 0.0) or 0.0)
                labels = clean_labels(r.get("labels", []), confidence)

                by_category[category] = {
                    "category": category,
                    "llm_labels": labels,
                    "llm_confidence": confidence,
                    "llm_reason": str(r.get("reason", "")).strip(),
                    "llm_failed": False,
                }

            out = []
            for c in categories:
                c_norm = normalize_category(c)
                out.append(
                    by_category.get(
                        c_norm,
                        {
                            "category": c_norm,
                            "llm_labels": ["Other"],
                            "llm_confidence": 0.0,
                            "llm_reason": "missing from response",
                            "llm_failed": True,
                        },
                    )
                )

            return out

        except Exception as e:
            wait = 2 ** attempt
            print(f"LLM batch failed attempt={attempt + 1}: {e}; sleep={wait}s")
            time.sleep(wait)

    return [
        {
            "category": normalize_category(c),
            "llm_labels": ["Other"],
            "llm_confidence": 0.0,
            "llm_reason": "failed after retries",
            "llm_failed": True,
        }
        for c in categories
    ]


def final_labels(row: pd.Series) -> list[str]:
    regex_labs = row["regex_labels"]
    llm_labs = row.get("llm_labels", None)
    llm_conf = row.get("llm_confidence", 0.0)

    labels = []

    # 1. Keep topical regex labels
    labels.extend([x for x in regex_labs if x in TOPICAL_LABELS])

    # 2. Add confident topical LLM labels
    if isinstance(llm_labs, list) and llm_conf >= CONFIDENCE_THRESHOLD:
        labels.extend([x for x in llm_labs if x in TOPICAL_LABELS])

    # 3. Deduplicate, preserving order
    labels = list(dict.fromkeys(labels))

    # 4. If any topical label exists, use those.
    # Do not include Maintenance together with topical labels.
    if labels:
        return labels

    # 5. Maintenance only if no topical label exists
    regex_maintenance = "Maintenance" in regex_labs
    llm_maintenance = (
        isinstance(llm_labs, list)
        and llm_conf >= CONFIDENCE_THRESHOLD
        and "Maintenance" in llm_labs
    )

    if regex_maintenance or llm_maintenance:
        return ["Maintenance"]

    return ["Other"]


def build_category_freq(input_path: Path) -> pd.DataFrame:
    df = read_table(input_path)

    if "category" not in df.columns:
        raise ValueError("Input must contain a 'category' column.")

    df["category"] = df["category"].map(normalize_category)

    if "n_pages" in df.columns:
        out = df[["category", "n_pages"]].drop_duplicates("category").copy()
    elif "page_id" in df.columns:
        out = (
            df.groupby("category")
            .agg(n_pages=("page_id", "nunique"))
            .reset_index()
        )
    else:
        out = (
            df.groupby("category")
            .size()
            .rename("n_pages")
            .reset_index()
        )

    out = out[out["category"].ne("")]
    out = out.sort_values("n_pages", ascending=False).reset_index(drop=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-path", required=True, help="page_cat or cat_freq parquet/csv")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=os.getenv("FOUNDRY_MODEL", "gpt-5.1-chat"))
    parser.add_argument("--llm-top-n", type=int, default=20000)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cat_freq = build_category_freq(input_path)

    cat_freq["regex_labels"] = cat_freq["category"].map(regex_labels)
    cat_freq["regex_has_topic"] = cat_freq["regex_labels"].map(
        lambda xs: any(x in TOPICAL_LABELS for x in xs)
    )
    cat_freq["regex_is_maintenance"] = cat_freq["regex_labels"].map(
        lambda xs: "Maintenance" in xs
    )

    # Conservative LLM target:
    # - high-frequency categories
    # - regex Other
    # - maintenance+topic mixed cases
    # - maintenance-only high-frequency can be checked too, but usually not necessary
    cat_freq["needs_llm"] = (
        cat_freq["regex_labels"].map(lambda xs: xs == ["Other"])
        | (
            cat_freq["regex_is_maintenance"]
            & cat_freq["regex_has_topic"]
        )
    )

    llm_targets = (
        cat_freq.loc[cat_freq["needs_llm"]]
        .sort_values("n_pages", ascending=False)
        .head(args.llm_top_n)
        [["category", "n_pages"]]
        .copy()
    )

    checkpoint_path = output_dir / "llm_category_labels_checkpoint.csv"

    if args.resume and checkpoint_path.exists():
        done = pd.read_csv(checkpoint_path)
        done["llm_labels"] = done["llm_labels"].map(json.loads)
        done_categories = set(done["category"].map(normalize_category))
        all_llm_rows = done.to_dict("records")
        print(f"Resuming from checkpoint: {len(done_categories):,} categories done")
    else:
        done_categories = set()
        all_llm_rows = []

    remaining = [
        c for c in llm_targets["category"].tolist()
        if normalize_category(c) not in done_categories
    ]

    print(f"Total categories: {len(cat_freq):,}")
    print(f"LLM target categories: {len(llm_targets):,}")
    print(f"Remaining LLM categories: {len(remaining):,}")

    if remaining:
        client = get_azure_client()

        for start in range(0, len(remaining), args.batch_size):
            batch = remaining[start:start + args.batch_size]
            rows = classify_batch_llm(client, batch, args.model)
            all_llm_rows.extend(rows)

            # checkpoint
            ckpt = pd.DataFrame(all_llm_rows).copy()
            ckpt["llm_labels"] = ckpt["llm_labels"].map(
                lambda xs: json.dumps(xs, ensure_ascii=False)
            )
            ckpt.to_csv(checkpoint_path, index=False)

            if start % (args.batch_size * 10) == 0:
                print(f"Processed {start:,} / {len(remaining):,}")

    llm_df = pd.DataFrame(all_llm_rows)
    if not llm_df.empty:
        if isinstance(llm_df["llm_labels"].iloc[0], str):
            llm_df["llm_labels"] = llm_df["llm_labels"].map(json.loads)

    out = cat_freq.merge(
        llm_df[["category", "llm_labels", "llm_confidence", "llm_reason", "llm_failed"]]
        if not llm_df.empty
        else pd.DataFrame(columns=["category", "llm_labels", "llm_confidence", "llm_reason", "llm_failed"]),
        on="category",
        how="left",
    )

    out["llm_labels"] = out["llm_labels"].apply(
        lambda x: x if isinstance(x, list) else None
    )
    out["llm_confidence"] = out["llm_confidence"].fillna(0.0)
    out["llm_failed"] = out["llm_failed"].fillna(False)

    out["final_labels"] = out.apply(final_labels, axis=1)
    out["final_is_other"] = out["final_labels"].map(lambda xs: xs == ["Other"])
    out["final_is_maintenance"] = out["final_labels"].map(lambda xs: "Maintenance" in xs)
    out["final_has_topic"] = out["final_labels"].map(
        lambda xs: any(x in TOPICAL_LABELS for x in xs)
    )

    # Save list columns as JSON for CSV compatibility.
    parquet_path = output_dir / "category_topic_map_hybrid.parquet"
    csv_path = output_dir / "category_topic_map_hybrid.csv"

    out.to_parquet(parquet_path, index=False)

    csv_out = out.copy()
    for col in ["regex_labels", "llm_labels", "final_labels"]:
        csv_out[col] = csv_out[col].map(
            lambda xs: json.dumps(xs, ensure_ascii=False) if isinstance(xs, list) else ""
        )
    csv_out.to_csv(csv_path, index=False)

    print(f"Saved: {parquet_path}")
    print(f"Saved: {csv_path}")
    print(out["final_has_topic"].mean())
    print(out["final_labels"].astype(str).value_counts().head(20))


if __name__ == "__main__":
    main()