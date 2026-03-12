#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import io
import re
from typing import Optional

import pandas as pd


def safe_int(x: str) -> Optional[int]:
    x = x.strip()
    if x.upper() == "NULL":
        return None
    try:
        return int(x)
    except ValueError:
        return None


def load_change_tag_def(sql_path: str) -> pd.DataFrame:
    """
    Parse change_tag_def.sql and return:
      ctd_id, ctd_name
    """
    rows = []
    pattern = re.compile(r"\((\d+),'([^']+)',(\d+),(\d+)\)")

    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("INSERT INTO"):
                continue
            matches = pattern.findall(line)
            for m in matches:
                ctd_id, ctd_name, _, _ = m
                rows.append({
                    "ctd_id": int(ctd_id),
                    "ctd_name": ctd_name,
                })

    return pd.DataFrame(rows)


def load_change_tag(sql_path: str) -> pd.DataFrame:
    """
    Parse change_tag.sql and return:
      ct_rev_id, ctd_id
    """
    rows = []

    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("INSERT INTO"):
                continue

            values_str = line.split("VALUES", 1)[1].strip().rstrip(";")
            tuples = values_str.split("),(")

            for t in tuples:
                t = t.strip("()")
                reader = csv.reader(
                    io.StringIO(t),
                    quotechar="'",
                    delimiter=",",
                    escapechar="\\"
                )
                parts = next(reader)

                try:
                    # MediaWiki change_tag schema:
                    # ct_id, ct_rc_id, ct_log_id, ct_rev_id, ct_params, ct_tag_id
                    rev_id = safe_int(parts[3])
                    tag_id = safe_int(parts[5])

                    if rev_id is not None and tag_id is not None:
                        rows.append({
                            "ct_rev_id": rev_id,
                            "ctd_id": tag_id,
                        })
                except Exception:
                    continue

    return pd.DataFrame(rows)


def build_revisions_with_wikivault(
    revisions_parquet: str,
    change_tag_sql: str,
    change_tag_def_sql: str,
    output_parquet: str,
) -> None:
    print("Loading revisions parquet ...")
    revisions = pd.read_parquet(revisions_parquet)

    if "rev_id" not in revisions.columns:
        raise ValueError("revisions parquet must contain 'rev_id' column.")
    if "comment" not in revisions.columns:
        print("Warning: 'comment' column not found. Using empty comments.")
        revisions["comment"] = ""

    print("Loading change_tag_def.sql ...")
    change_tag_def = load_change_tag_def(change_tag_def_sql)

    print("Loading change_tag.sql ...")
    change_tag = load_change_tag(change_tag_sql)

    print("Joining tag tables ...")
    tags = change_tag.merge(change_tag_def, on="ctd_id", how="left")

    # Keep only revisions with wikivault tag
    tags["ctd_name_lower"] = tags["ctd_name"].fillna("").str.lower()
    wv_tag_revs = (
        tags.loc[tags["ctd_name_lower"] == "wikivault", ["ct_rev_id"]]
        .drop_duplicates()
        .assign(is_wikivault_tag=True)
    )

    print("Merging with revisions ...")
    merged = revisions.merge(
        wv_tag_revs,
        left_on="rev_id",
        right_on="ct_rev_id",
        how="left"
    )

    merged["is_wikivault_tag"] = merged["is_wikivault_tag"].fillna(False)
    merged["wikivault_in_comment"] = (
        merged["comment"]
        .fillna("")
        .astype(str)
        .str.contains("wikivault", case=False, regex=False)
    )
    merged["is_wikivault"] = merged["is_wikivault_tag"] | merged["wikivault_in_comment"]

    if "ct_rev_id" in merged.columns:
        merged = merged.drop(columns=["ct_rev_id"])

    print(f"Saving to {output_parquet} ...")
    merged.to_parquet(output_parquet, index=False, compression="zstd")
    print("Done! ✅")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--revisions-parquet", required=True, help="Path to revisions_full.parquet")
    ap.add_argument("--change-tag-sql", required=True, help="Path to change_tag.sql")
    ap.add_argument("--change-tag-def-sql", required=True, help="Path to change_tag_def.sql")
    ap.add_argument("--output", required=True, help="Output parquet path")

    args = ap.parse_args()

    build_revisions_with_wikivault(
        revisions_parquet=args.revisions_parquet,
        change_tag_sql=args.change_tag_sql,
        change_tag_def_sql=args.change_tag_def_sql,
        output_parquet=args.output,
    )