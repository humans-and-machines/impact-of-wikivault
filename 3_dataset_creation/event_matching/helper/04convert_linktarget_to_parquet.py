#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import io
from pathlib import Path

import pandas as pd


LINKTARGET_SQL = "data/1_raw/20260301/sql/kowiki-20260301-linktarget.sql"
OUT_LINKTARGET = "data/3_analysis/labor/kowiki-20260301-linktarget.parquet"


def split_sql_tuples(values: str):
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


def convert_linktarget():
    rows = []

    for i, row in enumerate(iter_insert_rows(LINKTARGET_SQL, "linktarget")):
        rows.append(row)

        if i > 0 and i % 1_000_000 == 0:
            print(f"parsed {i:,} rows")

    df = pd.DataFrame(
        rows,
        columns=["lt_id", "lt_namespace", "lt_title"],
    )

    df["lt_id"] = df["lt_id"].astype("int64")
    df["lt_namespace"] = df["lt_namespace"].astype("int16")
    df["lt_title"] = (
        df["lt_title"]
        .astype(str)
        .str.replace("_", " ", regex=False)
    )

    df.to_parquet(OUT_LINKTARGET, index=False)

    print("saved", OUT_LINKTARGET, df.shape)
    print(df.head())
    print(df["lt_namespace"].value_counts().head(20))


if __name__ == "__main__":
    convert_linktarget()