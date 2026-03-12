#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Build canonical kowiki pageviews by attaching page_id, "
            "resolving redirects, and attaching canonical page metadata."
        )
    )
    ap.add_argument(
        "--pageviews-parquet",
        required=True,
        help="Path to merged kowiki_pageviews.parquet"
    )
    ap.add_argument(
        "--page-attributes-parquet",
        required=True,
        help="Path to page_attributes.parquet"
    )
    ap.add_argument(
        "--redirect-lookup-parquet",
        required=True,
        help="Path to kowiki_redirect_lookup.parquet"
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output parquet path"
    )
    ap.add_argument(
        "--article-only",
        action="store_true",
        help="If set, keep only canonical namespace 0 pages"
    )
    args = ap.parse_args()

    pageviews_path = Path(args.pageviews_parquet)
    page_attr_path = Path(args.page_attributes_parquet)
    redirect_lookup_path = Path(args.redirect_lookup_parquet)
    output_path = Path(args.output)

    print(f"Reading pageviews: {pageviews_path}")
    pv = pd.read_parquet(pageviews_path)
    print(f"Loaded pageview rows: {len(pv):,}")

    print(f"Reading page attributes: {page_attr_path}")
    pa = pd.read_parquet(page_attr_path)
    print(f"Loaded page attribute rows: {len(pa):,}")

    print(f"Reading redirect lookup: {redirect_lookup_path}")
    rl = pd.read_parquet(redirect_lookup_path)
    print(f"Loaded redirect lookup rows: {len(rl):,}")

    # -------------------------
    # Schema checks
    # -------------------------
    required_pv = {"date", "title", "views"}
    required_pa = {"page_id", "page_title", "page_namespace", "page_is_redirect"}
    required_rl = {"redirect_page_id", "target_page_id"}

    missing_pv = required_pv - set(pv.columns)
    missing_pa = required_pa - set(pa.columns)
    missing_rl = required_rl - set(rl.columns)

    if missing_pv:
        raise ValueError(f"Missing columns in pageviews parquet: {missing_pv}")
    if missing_pa:
        raise ValueError(f"Missing columns in page_attributes parquet: {missing_pa}")
    if missing_rl:
        raise ValueError(f"Missing columns in redirect lookup parquet: {missing_rl}")

    # -------------------------
    # Dtype stabilization
    # -------------------------
    pv = pv.copy()
    pa = pa.copy()
    rl = rl.copy()

    pv["title"] = pv["title"].astype("string")
    pv["views"] = pd.to_numeric(pv["views"], errors="coerce").fillna(0).astype("int64")

    pa["page_id"] = pd.to_numeric(pa["page_id"], errors="coerce").astype("Int64")
    pa["page_namespace"] = pd.to_numeric(pa["page_namespace"], errors="coerce").astype("Int64")
    pa["page_is_redirect"] = pd.to_numeric(pa["page_is_redirect"], errors="coerce").astype("Int64")
    pa["page_title"] = pa["page_title"].astype("string")

    rl["redirect_page_id"] = pd.to_numeric(rl["redirect_page_id"], errors="coerce").astype("Int64")
    rl["target_page_id"] = pd.to_numeric(rl["target_page_id"], errors="coerce").astype("Int64")

    # -------------------------
    # 1) Direct title -> page_id match
    # -------------------------
    direct_lookup = (
        pa[["page_id", "page_title", "page_is_redirect"]]
        .dropna(subset=["page_id", "page_title"])
        .drop_duplicates(subset=["page_title"], keep="first")
        .rename(columns={
            "page_id": "matched_page_id_raw",
            "page_title": "title",
            "page_is_redirect": "matched_page_is_redirect_raw",
        })
        .copy()
    )

    print("Applying direct title -> page_id match...")
    df = pv.merge(
        direct_lookup,
        on="title",
        how="left"
    )

    direct_rows = df["matched_page_id_raw"].notna().sum()
    print(f"Direct matched rows: {direct_rows:,} / {len(df):,} ({direct_rows / len(df):.2%})")

    # -------------------------
    # 2) Resolve redirect page_id -> target_page_id
    # -------------------------
    redirect_map = (
        rl[["redirect_page_id", "target_page_id"]]
        .dropna(subset=["redirect_page_id"])
        .drop_duplicates(subset=["redirect_page_id"], keep="first")
        .copy()
    )

    print("Resolving redirect page_ids to canonical target_page_ids...")
    df = df.merge(
        redirect_map,
        left_on="matched_page_id_raw",
        right_on="redirect_page_id",
        how="left"
    )

    # canonical page_id:
    # if target_page_id exists, use it; else keep matched_page_id_raw
    df["canonical_page_id"] = df["target_page_id"].fillna(df["matched_page_id_raw"]).astype("Int64")

    # whether redirect was resolved
    df["was_redirect_resolved"] = df["target_page_id"].notna()

    # initial match source
    df["match_source"] = "unmatched"
    df.loc[df["matched_page_id_raw"].notna(), "match_source"] = "direct"
    df.loc[df["was_redirect_resolved"], "match_source"] = "redirect_resolved"

    # -------------------------
    # 3) Attach canonical metadata from page_attributes
    # -------------------------
    canonical_lookup = (
        pa[["page_id", "page_title", "page_namespace", "page_is_redirect"]]
        .dropna(subset=["page_id"])
        .drop_duplicates(subset=["page_id"], keep="first")
        .rename(columns={
            "page_id": "canonical_page_id",
            "page_title": "canonical_page_title",
            "page_namespace": "canonical_page_namespace",
            "page_is_redirect": "canonical_page_is_redirect",
        })
        .copy()
    )

    print("Attaching canonical page metadata...")
    df = df.merge(
        canonical_lookup,
        on="canonical_page_id",
        how="left"
    )

    # -------------------------
    # Diagnostics
    # -------------------------
    total_rows = len(df)
    total_views = int(df["views"].sum())

    matched_rows = df["canonical_page_id"].notna().sum()
    matched_views = int(df.loc[df["canonical_page_id"].notna(), "views"].sum())

    print("\n=== Overall match summary ===")
    print(f"Matched rows: {matched_rows:,} / {total_rows:,} ({matched_rows / total_rows:.2%})")
    print(f"Matched views: {matched_views:,} / {total_views:,} ({matched_views / total_views:.2%})")

    print("\n=== Match source breakdown (rows) ===")
    print(df["match_source"].value_counts(dropna=False))

    print("\n=== Match source breakdown (views) ===")
    print(
        df.groupby("match_source", dropna=False)["views"]
        .sum()
        .sort_values(ascending=False)
    )

    if "canonical_page_namespace" in df.columns:
        print("\n=== Canonical namespace breakdown (views, matched only) ===")
        print(
            df.loc[df["canonical_page_id"].notna()]
            .groupby("canonical_page_namespace")["views"]
            .sum()
            .sort_values(ascending=False)
            .head(20)
        )

    if "canonical_page_is_redirect" in df.columns:
        print("\n=== Canonical page_is_redirect after resolution ===")
        print(df["canonical_page_is_redirect"].value_counts(dropna=False))
        # Ideally canonical_page_is_redirect should be mostly 0 for resolved rows.
        remaining_redirect_rows = (df["canonical_page_is_redirect"] == 1).sum()
        print(f"Rows still pointing to redirect pages after resolution: {remaining_redirect_rows:,}")

    unmatched_top = (
        df.loc[df["canonical_page_id"].isna()]
        .groupby("title", dropna=False)["views"]
        .sum()
        .sort_values(ascending=False)
        .head(20)
        .reset_index()
    )

    print("\n=== Top 20 unmatched titles by views ===")
    if len(unmatched_top) == 0:
        print("No unmatched titles.")
    else:
        print(unmatched_top.to_string(index=False))

    # -------------------------
    # Optional article-only filter
    # -------------------------
    if args.article_only:
        before_rows = len(df)
        before_views = int(df["views"].sum())

        df = df.loc[df["canonical_page_namespace"] == 0].copy()

        after_rows = len(df)
        after_views = int(df["views"].sum())

        print("\n=== Applied article-only filter (canonical namespace == 0) ===")
        print(f"Rows kept: {after_rows:,} / {before_rows:,} ({after_rows / before_rows:.2%})")
        print(f"Views kept: {after_views:,} / {before_views:,} ({after_views / before_views:.2%})")

    # -------------------------
    # Final column ordering
    # -------------------------
    final_cols = [
        "date",
        "title",
        "views",
        "matched_page_id_raw",
        "matched_page_is_redirect_raw",
        "redirect_page_id",
        "target_page_id",
        "canonical_page_id",
        "canonical_page_title",
        "canonical_page_namespace",
        "canonical_page_is_redirect",
        "was_redirect_resolved",
        "match_source",
    ]

    final_cols = [c for c in final_cols if c in df.columns]
    out = df[final_cols].copy()

    out["title"] = out["title"].astype("string")
    if "canonical_page_title" in out.columns:
        out["canonical_page_title"] = out["canonical_page_title"].astype("string")
    if "match_source" in out.columns:
        out["match_source"] = out["match_source"].astype("string")

    for c in [
        "matched_page_id_raw",
        "matched_page_is_redirect_raw",
        "redirect_page_id",
        "target_page_id",
        "canonical_page_id",
        "canonical_page_namespace",
        "canonical_page_is_redirect",
    ]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")

    if "was_redirect_resolved" in out.columns:
        out["was_redirect_resolved"] = out["was_redirect_resolved"].astype(bool)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()