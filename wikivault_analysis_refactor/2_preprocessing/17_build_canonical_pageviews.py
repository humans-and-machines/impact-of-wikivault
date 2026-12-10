#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build canonical daily pageview dataset for Korean Wikipedia.

Inputs
------
1) pageviews parquet
   Required columns:
   - day
   - title
   - views

2) redirect lookup parquet
   Required columns:
   - redirect_page_id
   - redirect_namespace
   - redirect_title
   - target_namespace
   - target_title
   - target_page_id

3) page attributes parquet
   Required columns:
   - page_id
   - page_namespace
   - page_title
   - page_is_redirect

Outputs
-------
1) canonical pageviews parquet with columns:
   - day
   - page_id
   - title
   - target_namespace
   - views_target
   - views_redirect
   - views_total

2) match diagnostics parquet with columns:
   - day
   - title
   - views
   - match_type   (direct / redirect / unmatched)

Recommended usage
-----------------
python 2_preprocessing/17_build_canonical_pageviews.py \
    --pageviews-path data/preprocessed/pageviews/pageviews.parquet \
    --redirect-lookup-path data/preprocessed/redirects/kowiki_redirect_lookup.parquet \
    --page-attributes-path data/canonical/page_attributes/page_attributes.parquet \
    --output-path data/analysis/pageviews/pageviews_canonical.parquet \
    --diagnostics-path data/analysis/pageviews/pageviews_match_diagnostics.parquet \
    --target-namespace 0
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


REQUIRED_PAGEVIEWS_COLS = {"day", "title", "views"}
REQUIRED_REDIRECT_COLS = {
    "redirect_page_id",
    "redirect_namespace",
    "redirect_title",
    "target_namespace",
    "target_title",
    "target_page_id",
}
REQUIRED_PAGE_ATTR_COLS = {
    "page_id",
    "page_namespace",
    "page_title",
    "page_is_redirect",
}


def validate_columns(df: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{name} is missing required columns: {sorted(missing)}")


def normalize_title_series(s: pd.Series) -> pd.Series:
    """
    Conservative normalization only:
    - cast to pandas StringDtype
    - strip leading/trailing whitespace
    - replace spaces with underscores

    We intentionally do NOT:
    - remove punctuation / quotes
    - change case
    - apply aggressive Unicode normalization
    """
    s = s.astype("string")
    s = s.str.strip()
    s = s.str.replace(" ", "_", regex=False)
    return s


def normalize_pageviews(pageviews: pd.DataFrame) -> pd.DataFrame:
    pageviews = pageviews.copy()

    pageviews["day"] = pd.to_datetime(pageviews["day"], errors="coerce").dt.date
    pageviews["title"] = normalize_title_series(pageviews["title"])
    pageviews["views"] = pd.to_numeric(pageviews["views"], errors="coerce").fillna(0).astype("int64")

    pageviews = pageviews.dropna(subset=["day", "title"]).copy()
    pageviews = pageviews[pageviews["title"].str.len() > 0].copy()

    return pageviews


def normalize_redirect_lookup(redirects: pd.DataFrame) -> pd.DataFrame:
    redirects = redirects.copy()

    redirects["redirect_page_id"] = pd.to_numeric(redirects["redirect_page_id"], errors="coerce")
    redirects["redirect_namespace"] = pd.to_numeric(redirects["redirect_namespace"], errors="coerce")
    redirects["target_namespace"] = pd.to_numeric(redirects["target_namespace"], errors="coerce")
    redirects["target_page_id"] = pd.to_numeric(redirects["target_page_id"], errors="coerce")

    redirects["redirect_title"] = normalize_title_series(redirects["redirect_title"])
    redirects["target_title"] = normalize_title_series(redirects["target_title"])

    redirects = redirects.dropna(
        subset=[
            "redirect_namespace",
            "redirect_title",
            "target_namespace",
            "target_title",
            "target_page_id",
        ]
    ).copy()

    redirects["redirect_namespace"] = redirects["redirect_namespace"].astype("int64")
    redirects["target_namespace"] = redirects["target_namespace"].astype("int64")
    redirects["target_page_id"] = redirects["target_page_id"].astype("int64")

    return redirects


def normalize_page_attributes(page_attrs: pd.DataFrame) -> pd.DataFrame:
    page_attrs = page_attrs.copy()

    page_attrs["page_id"] = pd.to_numeric(page_attrs["page_id"], errors="coerce")
    page_attrs["page_namespace"] = pd.to_numeric(page_attrs["page_namespace"], errors="coerce")
    page_attrs["page_is_redirect"] = pd.to_numeric(page_attrs["page_is_redirect"], errors="coerce")

    page_attrs["page_title"] = normalize_title_series(page_attrs["page_title"])

    page_attrs = page_attrs.dropna(
        subset=["page_id", "page_namespace", "page_title", "page_is_redirect"]
    ).copy()

    page_attrs["page_id"] = page_attrs["page_id"].astype("int64")
    page_attrs["page_namespace"] = page_attrs["page_namespace"].astype("int64")
    page_attrs["page_is_redirect"] = page_attrs["page_is_redirect"].astype("int64")

    return page_attrs


def build_canonical_pageviews(
    pageviews: pd.DataFrame,
    redirects: pd.DataFrame,
    page_attrs: pd.DataFrame,
    target_namespace: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """
    Returns
    -------
    canonical_out : DataFrame
        Final canonical pageview dataset

    diagnostics_out : DataFrame
        Row-level matching results with columns:
        - day
        - title
        - views
        - match_type

    stats : dict
        Coverage / matching summary statistics

    unmatched_top : DataFrame
        Top unmatched titles by total views
    """

    # Canonical target pages:
    # namespace == target_namespace and non-redirect only
    canonical_pages = (
        page_attrs.loc[
            (page_attrs["page_namespace"] == target_namespace)
            & (page_attrs["page_is_redirect"] == 0),
            ["page_id", "page_namespace", "page_title"],
        ]
        .drop_duplicates(subset=["page_title"])
        .rename(
            columns={
                "page_namespace": "target_namespace",
                "page_title": "title",
            }
        )
        .copy()
    )

    # Redirect titles that map within the target namespace
    redirects_ns = (
        redirects.loc[
            (redirects["redirect_namespace"] == target_namespace)
            & (redirects["target_namespace"] == target_namespace),
            ["redirect_title", "target_namespace", "target_title", "target_page_id"],
        ]
        .drop_duplicates(subset=["redirect_title"])
        .rename(
            columns={
                "redirect_title": "title",
                "target_title": "canonical_title",
                "target_page_id": "page_id",
            }
        )
        .copy()
    )

    # Keep only redirect rows whose target is a known canonical page
    canonical_key = canonical_pages[["page_id", "title"]].rename(
        columns={"title": "canonical_title"}
    )

    redirects_ns = redirects_ns.merge(
        canonical_key,
        on=["page_id", "canonical_title"],
        how="inner",
    )

    canonical_title_set = set(canonical_pages["title"].dropna().tolist())
    redirect_title_set = set(redirects_ns["title"].dropna().tolist())

    pv = pageviews.copy()
    pv["match_type"] = "unmatched"

    pv.loc[pv["title"].isin(canonical_title_set), "match_type"] = "direct"
    pv.loc[
        (pv["match_type"] == "unmatched")
        & (pv["title"].isin(redirect_title_set)),
        "match_type",
    ] = "redirect"

    diagnostics_out = pv[["day", "title", "views", "match_type"]].copy()

    # Direct target-title views
    direct_hits = pv.loc[pv["match_type"] == "direct"].merge(
        canonical_pages,
        on="title",
        how="inner",
    )

    direct_agg = (
        direct_hits.groupby(
            ["day", "page_id", "title", "target_namespace"],
            as_index=False,
            sort=False,
        )["views"]
        .sum()
        .rename(columns={"views": "views_target"})
    )

    # Redirect-title views
    redirect_hits = pv.loc[pv["match_type"] == "redirect"].merge(
        redirects_ns,
        on="title",
        how="inner",
    )

    redirect_agg = (
        redirect_hits.groupby(
            ["day", "page_id", "canonical_title", "target_namespace"],
            as_index=False,
            sort=False,
        )["views"]
        .sum()
        .rename(
            columns={
                "canonical_title": "title",
                "views": "views_redirect",
            }
        )
    )

    # Combine direct + redirect views at canonical page level
    canonical_out = direct_agg.merge(
        redirect_agg,
        on=["day", "page_id", "title", "target_namespace"],
        how="outer",
    )

    canonical_out["views_target"] = canonical_out["views_target"].fillna(0).astype("int64")
    canonical_out["views_redirect"] = canonical_out["views_redirect"].fillna(0).astype("int64")
    canonical_out["views_total"] = canonical_out["views_target"] + canonical_out["views_redirect"]

    canonical_out = canonical_out.sort_values(
        ["day", "page_id"], kind="stable"
    ).reset_index(drop=True)

    unmatched = pv.loc[pv["match_type"] == "unmatched"].copy()
    unmatched_top = (
        unmatched.groupby("title", as_index=False)["views"]
        .sum()
        .sort_values("views", ascending=False, kind="stable")
        .reset_index(drop=True)
    )

    stats = {
        # sizes
        "canonical_pages_in_namespace": int(len(canonical_pages)),
        "redirects_in_namespace": int(len(redirects_ns)),
        "output_rows": int(len(canonical_out)),

        # row-level coverage
        "input_pageview_rows": int(len(pv)),
        "matched_direct_rows": int((pv["match_type"] == "direct").sum()),
        "matched_redirect_rows": int((pv["match_type"] == "redirect").sum()),
        "unmatched_rows": int((pv["match_type"] == "unmatched").sum()),

        # unique-title-level coverage
        "input_unique_titles": int(pv["title"].nunique(dropna=True)),
        "matched_direct_unique_titles": int(
            pv.loc[pv["match_type"] == "direct", "title"].nunique(dropna=True)
        ),
        "matched_redirect_unique_titles": int(
            pv.loc[pv["match_type"] == "redirect", "title"].nunique(dropna=True)
        ),
        "unmatched_unique_titles": int(
            pv.loc[pv["match_type"] == "unmatched", "title"].nunique(dropna=True)
        ),

        # views-level coverage
        "sum_views_input": int(pv["views"].sum()),
        "sum_views_direct_matched": int(
            pv.loc[pv["match_type"] == "direct", "views"].sum()
        ),
        "sum_views_redirect_matched": int(
            pv.loc[pv["match_type"] == "redirect", "views"].sum()
        ),
        "sum_views_unmatched": int(
            pv.loc[pv["match_type"] == "unmatched", "views"].sum()
        ),
        "sum_views_output_total": int(canonical_out["views_total"].sum()) if len(canonical_out) else 0,
    }

    return canonical_out, diagnostics_out, stats, unmatched_top


def print_coverage(stats: dict) -> None:
    row_match_rate = 100 * (
        (stats["matched_direct_rows"] + stats["matched_redirect_rows"])
        / stats["input_pageview_rows"]
    ) if stats["input_pageview_rows"] else 0.0

    title_match_rate = 100 * (
        (stats["matched_direct_unique_titles"] + stats["matched_redirect_unique_titles"])
        / stats["input_unique_titles"]
    ) if stats["input_unique_titles"] else 0.0

    view_match_rate = 100 * (
        (stats["sum_views_direct_matched"] + stats["sum_views_redirect_matched"])
        / stats["sum_views_input"]
    ) if stats["sum_views_input"] else 0.0

    print("\nCoverage:")
    print(f"  - row match rate:   {row_match_rate:.2f}%")
    print(f"  - title match rate: {title_match_rate:.2f}%")
    print(f"  - view match rate:  {view_match_rate:.2f}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--pageviews-path",
        required=True,
        help="Path to pageviews.parquet",
    )
    ap.add_argument(
        "--redirect-lookup-path",
        required=True,
        help="Path to kowiki_redirect_lookup.parquet",
    )
    ap.add_argument(
        "--page-attributes-path",
        required=True,
        help="Path to page_attributes.parquet",
    )
    ap.add_argument(
        "--output-path",
        required=True,
        help="Path to output canonical pageviews parquet",
    )
    ap.add_argument(
        "--diagnostics-path",
        required=True,
        help="Path to output pageviews_match_diagnostics.parquet",
    )
    ap.add_argument(
        "--target-namespace",
        type=int,
        default=0,
        help="Target namespace to canonicalize (default: 0)",
    )
    args = ap.parse_args()

    pageviews_path = Path(args.pageviews_path)
    redirect_lookup_path = Path(args.redirect_lookup_path)
    page_attributes_path = Path(args.page_attributes_path)
    output_path = Path(args.output_path)
    diagnostics_path = Path(args.diagnostics_path)

    print(f"[1/6] Reading pageviews: {pageviews_path}")
    pageviews = pd.read_parquet(pageviews_path)
    validate_columns(pageviews, REQUIRED_PAGEVIEWS_COLS, "pageviews")
    pageviews = normalize_pageviews(pageviews)

    print(f"[2/6] Reading redirect lookup: {redirect_lookup_path}")
    redirects = pd.read_parquet(redirect_lookup_path)
    validate_columns(redirects, REQUIRED_REDIRECT_COLS, "redirect_lookup")
    redirects = normalize_redirect_lookup(redirects)

    print(f"[3/6] Reading page attributes: {page_attributes_path}")
    page_attrs = pd.read_parquet(page_attributes_path)
    validate_columns(page_attrs, REQUIRED_PAGE_ATTR_COLS, "page_attributes")
    page_attrs = normalize_page_attributes(page_attrs)

    print("[4/6] Building canonical pageview dataset")
    canonical_out, diagnostics_out, stats, unmatched_top = build_canonical_pageviews(
        pageviews=pageviews,
        redirects=redirects,
        page_attrs=page_attrs,
        target_namespace=args.target_namespace,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    diagnostics_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[5/6] Writing canonical output: {output_path}")
    canonical_out.to_parquet(output_path, index=False)

    print(f"[6/6] Writing diagnostics output: {diagnostics_path}")
    diagnostics_out.to_parquet(diagnostics_path, index=False)

    print("\nDone.")
    print("Summary stats:")
    for k, v in stats.items():
        print(f"  - {k}: {v:,}")

    print_coverage(stats)

    print("\nTop 20 unmatched titles by views:")
    if len(unmatched_top) == 0:
        print("  (none)")
    else:
        print(unmatched_top.head(20).to_string(index=False))


if __name__ == "__main__":
    main()