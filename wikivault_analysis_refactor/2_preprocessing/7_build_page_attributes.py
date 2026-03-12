#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Build page-level parquet for Korean Wikipedia.

Output includes:

From kowiki page.sql:
- page_id
- page_namespace
- page_title
- page_is_redirect
- page_latest
- page_len

From revisions parquet:
- total_edit_count
- nonbot_edit_count
- bot_edit_count
- logged_in_nonbot_editor_count
- wv_edited
- page_created_timestamp

From langlinks.sql + enwiki page.sql:
- interlink_type
    0 = none
    1 = en_only
    2 = non_en_only
    3 = en_and_non_en
- interlink_langs
- en_title
- en_page_id
"""

import argparse
import csv
import io
import re
from typing import Optional

import pandas as pd


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------

def safe_int(x: str) -> Optional[int]:
    x = str(x).strip()
    if x.upper() == "NULL" or x == "":
        return None
    try:
        return int(x)
    except ValueError:
        return None


# ---------------------------------------------------------------------
# Parse kowiki page.sql
# ---------------------------------------------------------------------

def parse_kowiki_page_sql(page_sql_path: str) -> pd.DataFrame:
    """
    Parse kowiki page.sql and return page metadata.

    Observed schema in this dump:
      [0]  page_id
      [1]  page_namespace
      [2]  page_title
      [3]  page_is_redirect
      [4]  page_is_new
      [5]  page_random
      [6]  page_touched
      [7]  page_links_updated
      [8]  page_latest
      [9]  page_len
      [10] page_content_model
      [11] page_lang
    """
    print(f"Parsing kowiki page.sql: {page_sql_path}")

    rows = []

    with open(page_sql_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            if not line.startswith("INSERT INTO"):
                continue

            try:
                values_str = line.split("VALUES", 1)[1].strip().rstrip(";")
            except Exception:
                continue

            tuples = values_str.split("),(")

            for t in tuples:
                t = t.strip("()")
                reader = csv.reader(
                    io.StringIO(t),
                    quotechar="'",
                    delimiter=",",
                    escapechar="\\"
                )
                try:
                    parts = next(reader)
                except Exception:
                    continue

                try:
                    page_id = safe_int(parts[0]) if len(parts) > 0 else None
                    page_namespace = safe_int(parts[1]) if len(parts) > 1 else None
                    page_title = parts[2] if len(parts) > 2 else None
                    page_is_redirect = safe_int(parts[3]) if len(parts) > 3 else None
                    page_latest = safe_int(parts[8]) if len(parts) > 8 else None
                    page_len = safe_int(parts[9]) if len(parts) > 9 else None

                    if page_id is not None:
                        rows.append({
                            "page_id": page_id,
                            "page_namespace": page_namespace,
                            "page_title": page_title,
                            "page_is_redirect": page_is_redirect,
                            "page_latest": page_latest,
                            "page_len": page_len,
                        })
                except Exception:
                    continue

            if i % 10000 == 0:
                print(f"  processed {i:,} lines, pages={len(rows):,}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["page_id"])
    print(f"Done. Parsed {len(df):,} KO pages.")
    return df


# ---------------------------------------------------------------------
# Parse enwiki page.sql -> en_title to en_page_id
# ---------------------------------------------------------------------

def parse_enwiki_page_sql(en_page_sql_path: str) -> pd.DataFrame:
    """
    Parse enwiki page.sql to get title -> page_id mapping.
    """
    print(f"Parsing enwiki page.sql: {en_page_sql_path}")

    rows = []

    with open(en_page_sql_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f, start=1):
            if not line.startswith("INSERT INTO"):
                continue

            try:
                values_str = line.split("VALUES", 1)[1].strip().rstrip(";")
            except Exception:
                continue

            tuples = values_str.split("),(")

            for t in tuples:
                t = t.strip("()")
                reader = csv.reader(
                    io.StringIO(t),
                    quotechar="'",
                    delimiter=",",
                    escapechar="\\"
                )
                try:
                    parts = next(reader)
                except Exception:
                    continue

                try:
                    page_id = safe_int(parts[0])
                    page_title = parts[2] if len(parts) > 2 else None

                    if page_id is not None and page_title is not None:
                        rows.append({
                            "en_page_id": page_id,
                            "en_title": page_title,
                        })
                except Exception:
                    continue

            if i % 10000 == 0:
                print(f"  processed {i:,} lines, en pages={len(rows):,}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["en_title"])
    print(f"Done. Parsed {len(df):,} EN pages.")
    return df


# ---------------------------------------------------------------------
# Parse langlinks.sql -> page-level interlink summary
# ---------------------------------------------------------------------

def parse_langlinks_sql(langlinks_sql_path: str, en_page_df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse langlinks.sql and build page-level interlink summary.

    Output columns:
      - page_id
      - interlink_langs
      - interlink_type
      - en_title
      - en_page_id
    """
    print(f"Parsing langlinks.sql: {langlinks_sql_path}")

    insert_pattern = re.compile(r"INSERT INTO `langlinks` VALUES (.+);")
    tuple_pattern = re.compile(r"\((\d+),'([^']+)','([^']+)'\)")

    rows = []
    decode_errors = 0

    with open(langlinks_sql_path, "rb") as f:
        for i, line_bytes in enumerate(f, start=1):
            try:
                line = line_bytes.decode("utf-8")
            except UnicodeDecodeError:
                decode_errors += 1
                try:
                    line = line_bytes.decode("latin-1")
                except Exception:
                    continue

            m = insert_pattern.search(line)
            if not m:
                continue

            values_str = m.group(1)

            for tup in tuple_pattern.finditer(values_str):
                page_id = int(tup.group(1))
                lang = tup.group(2)
                title = tup.group(3).replace("''", "'")

                rows.append({
                    "page_id": page_id,
                    "ll_lang": lang,
                    "ll_title": title,
                })

            if i % 10000 == 0:
                print(f"  processed {i:,} lines, langlinks={len(rows):,}")

    ll = pd.DataFrame(rows)

    if ll.empty:
        print("No langlinks found.")
        return pd.DataFrame(columns=[
            "page_id",
            "interlink_langs",
            "interlink_type",
            "en_title",
            "en_page_id",
        ])

    langs_df = (
        ll.groupby("page_id", as_index=False)["ll_lang"]
        .agg(lambda x: sorted(set(x)))
        .rename(columns={"ll_lang": "interlink_langs"})
    )

    flags = (
        ll.assign(
            has_en=ll["ll_lang"].eq("en"),
            has_non_en=~ll["ll_lang"].eq("en"),
        )
        .groupby("page_id", as_index=False)[["has_en", "has_non_en"]]
        .max()
    )

    flags["interlink_type"] = 0
    flags.loc[(flags["has_en"]) & (~flags["has_non_en"]), "interlink_type"] = 1
    flags.loc[(~flags["has_en"]) & (flags["has_non_en"]), "interlink_type"] = 2
    flags.loc[(flags["has_en"]) & (flags["has_non_en"]), "interlink_type"] = 3
    flags["interlink_type"] = flags["interlink_type"].astype("int8")

    en_links = ll[ll["ll_lang"] == "en"].copy()
    if not en_links.empty:
        en_links = en_links.rename(columns={"ll_title": "en_title"})
        en_links = en_links.drop_duplicates(subset=["page_id"])

        en_links = en_links.merge(
            en_page_df[["en_title", "en_page_id"]],
            on="en_title",
            how="left",
        )

        missing_mask = en_links["en_page_id"].isna()
        if missing_mask.any():
            en_lookup = en_page_df.copy()
            en_lookup["en_title_norm"] = en_lookup["en_title"].str.replace("_", " ", regex=False)

            en_links["en_title_norm"] = en_links["en_title"].str.replace("_", " ", regex=False)

            en_links = en_links.merge(
                en_lookup[["en_title_norm", "en_page_id"]].rename(columns={"en_page_id": "en_page_id_alt"}),
                on="en_title_norm",
                how="left"
            )
            en_links["en_page_id"] = en_links["en_page_id"].fillna(en_links["en_page_id_alt"])
            en_links = en_links.drop(columns=["en_title_norm", "en_page_id_alt"], errors="ignore")
    else:
        en_links = pd.DataFrame(columns=["page_id", "en_title", "en_page_id"])

    out = langs_df.merge(flags[["page_id", "interlink_type"]], on="page_id", how="left")
    out = out.merge(en_links[["page_id", "en_title", "en_page_id"]], on="page_id", how="left")

    print(f"Done. Built interlink summary for {len(out):,} pages. decode_errors={decode_errors:,}")
    return out


# ---------------------------------------------------------------------
# Build page-level summary from revisions parquet
# ---------------------------------------------------------------------

def build_page_revision_summary(
    revisions_parquet: str,
    user_attributes_parquet: str,
) -> pd.DataFrame:
    """
    Build page-level summary from revisions parquet.

    Needed outputs:
      - total_edit_count
      - nonbot_edit_count
      - bot_edit_count
      - logged_in_nonbot_editor_count
      - wv_edited
      - page_created_timestamp

    Logic:
      - anonymous if user_id is missing
      - bot if user_id exists and user_attributes.is_bot == 1
      - non-bot otherwise
    """
    print(f"Loading revisions parquet: {revisions_parquet}")
    df = pd.read_parquet(revisions_parquet)

    needed_cols = ["page_id", "timestamp", "user_id"]
    for c in needed_cols:
        if c not in df.columns:
            raise ValueError(f"Missing required column in revisions parquet: {c}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df["user_id"] = df["user_id"].astype("Int64")

    print(f"Loading user attributes parquet: {user_attributes_parquet}")
    user_df = pd.read_parquet(user_attributes_parquet, columns=["user_id", "is_bot"])
    user_df = user_df.drop_duplicates(subset=["user_id"]).copy()
    user_df["user_id"] = user_df["user_id"].astype("Int64")

    print("Merging bot flags onto revisions ...")
    df = df.merge(user_df, on="user_id", how="left")

    df["is_bot"] = df["is_bot"].fillna(0).astype(int)

    total_edit_count = (
        df.groupby("page_id", as_index=False)
        .size()
        .rename(columns={"size": "total_edit_count"})
    )

    if "parent_id" in df.columns:
        created_rows = df[df["parent_id"].isna()].copy()
        if not created_rows.empty:
            page_created = (
                created_rows.groupby("page_id", as_index=False)["timestamp"]
                .min()
                .rename(columns={"timestamp": "page_created_timestamp"})
            )
        else:
            page_created = (
                df.groupby("page_id", as_index=False)["timestamp"]
                .min()
                .rename(columns={"timestamp": "page_created_timestamp"})
            )
    else:
        page_created = (
            df.groupby("page_id", as_index=False)["timestamp"]
            .min()
            .rename(columns={"timestamp": "page_created_timestamp"})
        )

    bot_rows = df[(df["user_id"].notna()) & (df["is_bot"] == 1)].copy()
    nonbot_rows = df[df["is_bot"] != 1].copy()
    logged_in_nonbot_rows = df[(df["user_id"].notna()) & (df["is_bot"] != 1)].copy()

    bot_edit_count = (
        bot_rows.groupby("page_id", as_index=False)
        .size()
        .rename(columns={"size": "bot_edit_count"})
    )

    nonbot_edit_count = (
        nonbot_rows.groupby("page_id", as_index=False)
        .size()
        .rename(columns={"size": "nonbot_edit_count"})
    )

    logged_in_nonbot_editor_count = (
        logged_in_nonbot_rows.groupby("page_id", as_index=False)["user_id"]
        .nunique()
        .rename(columns={"user_id": "logged_in_nonbot_editor_count"})
    )

    if "is_wikivault" in df.columns:
        wv_edited = (
            df.groupby("page_id", as_index=False)["is_wikivault"]
            .max()
            .rename(columns={"is_wikivault": "wv_edited"})
        )
    else:
        wv_edited = pd.DataFrame({
            "page_id": df["page_id"].drop_duplicates(),
            "wv_edited": 0
        })

    out = total_edit_count.merge(nonbot_edit_count, on="page_id", how="left")
    out = out.merge(bot_edit_count, on="page_id", how="left")
    out = out.merge(logged_in_nonbot_editor_count, on="page_id", how="left")
    out = out.merge(wv_edited, on="page_id", how="left")
    out = out.merge(page_created, on="page_id", how="left")

    out["nonbot_edit_count"] = out["nonbot_edit_count"].fillna(0).astype(int)
    out["bot_edit_count"] = out["bot_edit_count"].fillna(0).astype(int)
    out["logged_in_nonbot_editor_count"] = out["logged_in_nonbot_editor_count"].fillna(0).astype(int)
    out["wv_edited"] = out["wv_edited"].fillna(0).astype(int)

    print(f"Done. Built revision summary for {len(out):,} pages.")
    return out


# ---------------------------------------------------------------------
# Build final page-level parquet
# ---------------------------------------------------------------------

def build_page_level_parquet(
    revisions_parquet: str,
    user_attributes_parquet: str,
    kowiki_page_sql: str,
    langlinks_sql: str,
    enwiki_page_sql: str,
    output_parquet: str,
) -> None:
    ko_page_df = parse_kowiki_page_sql(kowiki_page_sql)
    en_page_df = parse_enwiki_page_sql(enwiki_page_sql)
    rev_summary_df = build_page_revision_summary(
        revisions_parquet=revisions_parquet,
        user_attributes_parquet=user_attributes_parquet,
    )
    interlink_df = parse_langlinks_sql(langlinks_sql, en_page_df)

    print("Merging all page-level components ...")
    final = ko_page_df.merge(rev_summary_df, on="page_id", how="left")
    final = final.merge(interlink_df, on="page_id", how="left")

    for col in [
        "total_edit_count",
        "nonbot_edit_count",
        "bot_edit_count",
        "logged_in_nonbot_editor_count",
        "wv_edited",
    ]:
        if col not in final.columns:
            final[col] = 0
        final[col] = final[col].fillna(0).astype(int)

    if "interlink_type" not in final.columns:
        final["interlink_type"] = 0
    final["interlink_type"] = final["interlink_type"].fillna(0).astype("int8")

    if "interlink_langs" not in final.columns:
        final["interlink_langs"] = [[] for _ in range(len(final))]
    else:
        final["interlink_langs"] = final["interlink_langs"].apply(
            lambda x: x if isinstance(x, list) else []
        )

    print(f"Saving to {output_parquet} ...")
    final.to_parquet(output_parquet, index=False, compression="zstd")
    print("Done! ✅")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument("--revisions-parquet", required=True, help="Path to revisions parquet")
    ap.add_argument("--user-attributes-parquet", required=True, help="Path to user_attributes.parquet")
    ap.add_argument("--kowiki-page-sql", required=True, help="Path to kowiki page.sql")
    ap.add_argument("--langlinks-sql", required=True, help="Path to kowiki langlinks.sql")
    ap.add_argument("--enwiki-page-sql", required=True, help="Path to enwiki page.sql")
    ap.add_argument("--output", required=True, help="Output page-level parquet")

    args = ap.parse_args()

    build_page_level_parquet(
        revisions_parquet=args.revisions_parquet,
        user_attributes_parquet=args.user_attributes_parquet,
        kowiki_page_sql=args.kowiki_page_sql,
        langlinks_sql=args.langlinks_sql,
        enwiki_page_sql=args.enwiki_page_sql,
        output_parquet=args.output,
    )