#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import csv
import io
import pandas as pd


CATEGORY_SQL = "data/1_raw/20260301/sql/kowiki-20260301-category.sql"
CATEGORYLINKS_SQL = "data/1_raw/20260301/sql/kowiki-20260301-categorylinks.sql"

OUT_CATEGORY = "data/3_analysis/labor/kowiki-20260301-category.parquet"
OUT_CATEGORYLINKS_DIR = "data/3_analysis/labor/kowiki-20260301-categorylinks_parquet"


def split_sql_tuples(values: str):
    """
    Split SQL VALUES string:
    (1,'abc'),(2,'a,b'),(...)
    into raw tuple bodies:
    1,'abc'
    2,'a,b'
    """
    inside = False
    escape = False
    depth = 0
    start = None

    for i, ch in enumerate(values):
        if escape:
            escape = False
            continue

        if ch == "\\":
            escape = True
            continue

        if ch == "'":
            inside = not inside
            continue

        if inside:
            continue

        if ch == "(":
            if depth == 0:
                start = i + 1
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                yield values[start:i]


def parse_tuple_body(body: str):
    reader = csv.reader(
        io.StringIO(body),
        delimiter=",",
        quotechar="'",
        escapechar="\\",
        doublequote=False,
        strict=False,
    )
    return next(reader)


def iter_insert_rows(path: str, table_name: str):
    prefix = f"INSERT INTO `{table_name}` VALUES "

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.startswith(prefix):
                continue

            values = line[len(prefix):].rstrip(";\n")
            for body in split_sql_tuples(values):
                yield parse_tuple_body(body)


def convert_category():
    rows = []

    for row in iter_insert_rows(CATEGORY_SQL, "category"):
        rows.append(row)

    df = pd.DataFrame(
        rows,
        columns=["cat_id", "cat_title", "cat_pages", "cat_subcats", "cat_files"],
    )

    df["cat_id"] = df["cat_id"].astype("int64")
    df["cat_pages"] = df["cat_pages"].astype("int64")
    df["cat_subcats"] = df["cat_subcats"].astype("int64")
    df["cat_files"] = df["cat_files"].astype("int64")

    df["cat_title"] = (
        df["cat_title"]
        .astype(str)
        .str.replace("_", " ", regex=False)
    )

    df.to_parquet(OUT_CATEGORY, index=False)
    print("saved", OUT_CATEGORY, df.shape)
    print(df.head())


def convert_categorylinks():
    columns_raw = [
        "cl_from",
        "cl_sortkey",
        "cl_timestamp",
        "cl_sortkey_prefix",
        "cl_type",
        "cl_collation_id",
        "cl_target_id",
    ]

    keep_cols = ["cl_from", "cl_target_id", "cl_type"]

    rows = []

    for i, row in enumerate(iter_insert_rows(CATEGORYLINKS_SQL, "categorylinks")):
        rows.append(row)

        if i > 0 and i % 1_000_000 == 0:
            print(f"parsed {i:,} rows")

    df = pd.DataFrame(rows, columns=columns_raw)
    df = df[keep_cols].copy()

    df["cl_from"] = df["cl_from"].astype("int64")
    df["cl_target_id"] = df["cl_target_id"].astype("int64")
    df["cl_type"] = df["cl_type"].astype("category")

    df.to_parquet(OUT_CATEGORYLINKS_DIR, index=False)

    print("saved", OUT_CATEGORYLINKS_DIR, df.shape)

if __name__ == "__main__":
    convert_category()
    convert_categorylinks()