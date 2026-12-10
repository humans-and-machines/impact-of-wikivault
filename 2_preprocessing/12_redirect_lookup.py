#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import pandas as pd


def convert_sql_value(raw: str, was_quoted: bool):
    """
    Convert one SQL field value into a Python value.

    Rules:
    - quoted SQL values stay as Python str
    - unquoted NULL -> None
    - unquoted integers -> int
    - otherwise keep as str
    """
    if was_quoted:
        return raw

    if raw == "NULL":
        return None
    if raw == "":
        return ""

    try:
        return int(raw)
    except ValueError:
        return raw


def parse_values_payload(payload: str):
    """
    Parse a VALUES payload like:
      (1,0,'Title',NULL,NULL),(2,0,'1984',NULL,NULL)

    Important:
    - quoted strings remain strings, even if they look numeric
    - unquoted numerics become int
    - NULL becomes None
    """
    i = 0
    n = len(payload)

    while i < n:
        while i < n and payload[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break

        if payload[i] != "(":
            raise ValueError(f"Expected '(' at position {i}, got {payload[i]!r}")

        i += 1
        row = []
        field_chars = []
        in_string = False
        escape = False
        field_was_quoted = False

        while i < n:
            ch = payload[i]

            if in_string:
                if escape:
                    field_chars.append(ch)
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == "'":
                    in_string = False
                else:
                    field_chars.append(ch)
                i += 1
                continue

            if ch == "'":
                in_string = True
                field_was_quoted = True
                i += 1
                continue

            if ch == ",":
                raw = "".join(field_chars).strip()
                row.append(convert_sql_value(raw, was_quoted=field_was_quoted))
                field_chars = []
                field_was_quoted = False
                i += 1
                continue

            if ch == ")":
                raw = "".join(field_chars).strip()
                row.append(convert_sql_value(raw, was_quoted=field_was_quoted))
                i += 1
                break

            field_chars.append(ch)
            i += 1

        yield row


def iter_insert_rows(sql_path: Path, expected_table: str):
    """
    Yield parsed rows from lines like:
      INSERT INTO `page` VALUES (...),(...);
      INSERT INTO `redirect` VALUES (...),(...);

    Only parses INSERT lines for the specified table.
    """
    with open(sql_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()

            if not line.startswith("INSERT INTO"):
                continue
            if f"`{expected_table}`" not in line:
                continue

            values_idx = line.find("VALUES")
            if values_idx == -1:
                continue

            payload = line[values_idx + len("VALUES"):].strip()
            if payload.endswith(";"):
                payload = payload[:-1]

            yield from parse_values_payload(payload)


def build_page_lookup(page_sql: Path) -> pd.DataFrame:
    """
    Parse page.sql and extract:
      page_id, page_namespace, page_title, page_is_redirect
    """
    rows = []

    for row in iter_insert_rows(page_sql, "page"):
        # page schema:
        # [0] page_id
        # [1] page_namespace
        # [2] page_title
        # [3] page_is_redirect
        if len(row) < 4:
            continue

        rows.append(
            {
                "page_id": row[0],
                "page_namespace": row[1],
                "page_title": row[2],
                "page_is_redirect": row[3],
            }
        )

    page_df = pd.DataFrame(rows)

    if page_df.empty:
        raise ValueError(f"No rows parsed from page table: {page_sql}")

    page_df["page_id"] = pd.to_numeric(page_df["page_id"], errors="coerce").astype("Int64")
    page_df["page_namespace"] = pd.to_numeric(page_df["page_namespace"], errors="coerce").astype("Int64")
    page_df["page_is_redirect"] = pd.to_numeric(page_df["page_is_redirect"], errors="coerce").astype("Int64")
    page_df["page_title"] = page_df["page_title"].astype("string")

    return page_df


def build_redirect_lookup(redirect_sql: Path) -> pd.DataFrame:
    """
    Parse redirect.sql and extract:
      redirect_page_id, target_namespace, target_title

    redirect schema:
      [0] rd_from
      [1] rd_namespace
      [2] rd_title
      [3] rd_interwiki
      [4] rd_fragment

    We keep only local redirects (rd_interwiki is NULL or empty).
    """
    rows = []

    for row in iter_insert_rows(redirect_sql, "redirect"):
        if len(row) < 3:
            continue

        rd_interwiki = row[3] if len(row) > 3 else None

        # local redirects only
        if rd_interwiki not in (None, ""):
            continue

        rows.append(
            {
                "redirect_page_id": row[0],
                "target_namespace": row[1],
                "target_title": row[2],
            }
        )

    redir_df = pd.DataFrame(rows)

    if redir_df.empty:
        raise ValueError(f"No rows parsed from redirect table: {redirect_sql}")

    redir_df["redirect_page_id"] = pd.to_numeric(redir_df["redirect_page_id"], errors="coerce").astype("Int64")
    redir_df["target_namespace"] = pd.to_numeric(redir_df["target_namespace"], errors="coerce").astype("Int64")
    redir_df["target_title"] = redir_df["target_title"].astype("string")

    return redir_df


def main():
    ap = argparse.ArgumentParser(
        description="Build redirect_page_id -> target_page_id lookup from page.sql and redirect.sql"
    )
    ap.add_argument(
        "--page-sql",
        required=True,
        help="Path to page.sql"
    )
    ap.add_argument(
        "--redirect-sql",
        required=True,
        help="Path to redirect.sql"
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output parquet path"
    )
    args = ap.parse_args()

    page_sql = Path(args.page_sql)
    redirect_sql = Path(args.redirect_sql)
    output_path = Path(args.output)

    print(f"Reading page dump: {page_sql}")
    page_df = build_page_lookup(page_sql)
    print(f"Loaded pages: {len(page_df):,}")

    print(f"Reading redirect dump: {redirect_sql}")
    redirect_df = build_redirect_lookup(redirect_sql)
    print(f"Loaded local redirect rows: {len(redirect_df):,}")

    redirect_pages = (
        page_df.loc[page_df["page_is_redirect"] == 1, ["page_id", "page_namespace", "page_title"]]
        .rename(
            columns={
                "page_id": "redirect_page_id",
                "page_namespace": "redirect_namespace",
                "page_title": "redirect_title",
            }
        )
        .copy()
    )

    target_lookup = (
        page_df[["page_id", "page_namespace", "page_title"]]
        .rename(
            columns={
                "page_id": "target_page_id",
                "page_namespace": "target_namespace",
                "page_title": "target_title",
            }
        )
        .copy()
    )

    print("Merging redirect metadata...")
    merged = redirect_df.merge(
        redirect_pages,
        on="redirect_page_id",
        how="left"
    )

    print("Resolving target_page_id...")
    merged = merged.merge(
        target_lookup,
        on=["target_namespace", "target_title"],
        how="left"
    )

    merged = merged[
        [
            "redirect_page_id",
            "redirect_namespace",
            "redirect_title",
            "target_namespace",
            "target_title",
            "target_page_id",
        ]
    ].copy()

    # final dtype stabilization
    merged["redirect_title"] = merged["redirect_title"].astype("string")
    merged["target_title"] = merged["target_title"].astype("string")
    merged["redirect_page_id"] = pd.to_numeric(merged["redirect_page_id"], errors="coerce").astype("Int64")
    merged["redirect_namespace"] = pd.to_numeric(merged["redirect_namespace"], errors="coerce").astype("Int64")
    merged["target_namespace"] = pd.to_numeric(merged["target_namespace"], errors="coerce").astype("Int64")
    merged["target_page_id"] = pd.to_numeric(merged["target_page_id"], errors="coerce").astype("Int64")

    matched = merged["target_page_id"].notna().sum()
    total = len(merged)
    print(f"Resolved target_page_id: {matched:,} / {total:,} ({matched / total:.2%})")

    missing_redirect_meta = merged["redirect_title"].isna().sum()
    print(f"Rows missing redirect page metadata: {missing_redirect_meta:,}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(output_path, index=False)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()