#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import csv
import io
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


def iter_insert_tuples(sql_path: str):
    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("INSERT INTO"):
                continue
            values_str = line.split("VALUES", 1)[1].strip().rstrip(";")
            for t in values_str.split("),("):
                yield t.strip("()")


def load_user_groups(sql_path: str) -> pd.DataFrame:
    rows = []

    for t in iter_insert_tuples(sql_path):
        reader = csv.reader(
            io.StringIO(t),
            quotechar="'",
            delimiter=",",
            escapechar="\\"
        )
        parts = next(reader)

        user_id = safe_int(parts[0])
        group = parts[1].strip().strip("'") if len(parts) > 1 else None

        if user_id is not None and group:
            rows.append({"user_id": user_id, "group": group})

    return pd.DataFrame(rows)


def load_revisions_info(revisions_parquet: str) -> pd.DataFrame:
    usecols = ["user_id", "user_text", "timestamp", "is_wikivault"]
    df = pd.read_parquet(revisions_parquet, columns=usecols)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")

    df = df[df["user_id"].notna()].copy()
    df["user_id"] = df["user_id"].astype("Int64")

    # first edit timestamp
    first_edit = (
        df.groupby("user_id", as_index=False)["timestamp"]
        .min()
        .rename(columns={"timestamp": "first_edit_timestamp"})
    )

    # first username by earliest timestamp
    df_name = df.dropna(subset=["user_text"]).copy()
    df_name = df_name.sort_values(["user_id", "timestamp"], na_position="last")
    first_name = (
        df_name.groupby("user_id", as_index=False)["user_text"]
        .first()
        .rename(columns={"user_text": "user_name"})
    )

    # wikivault adopter
    wv_adopter = (
        df.groupby("user_id", as_index=False)["is_wikivault"]
        .max()
        .rename(columns={"is_wikivault": "is_wv_adopter"})
    )

    return (
        first_edit
        .merge(first_name, on="user_id", how="left")
        .merge(wv_adopter, on="user_id", how="left")
    )


def build_user_attributes(
    user_groups_sql: str,
    revisions_parquet: str,
    output_parquet: str
) -> None:
    print("Loading user_groups.sql ...")
    groups_df = load_user_groups(user_groups_sql)

    target_groups = ["sysop", "bot", "extendedconfirmed", "autopatrolled", "rollbacker"]
    groups_df = groups_df[groups_df["group"].isin(target_groups)].copy()

    if groups_df.empty:
        user_attrs = pd.DataFrame(columns=[
            "user_id",
            "is_sysop",
            "is_bot",
            "is_extendedconfirmed",
            "is_autopatrolled",
            "is_rollbacker",
        ])
    else:
        user_attrs = (
            groups_df.assign(value=1)
            .pivot_table(index="user_id", columns="group", values="value", fill_value=0)
            .reset_index()
            .rename(columns={
                "sysop": "is_sysop",
                "bot": "is_bot",
                "extendedconfirmed": "is_extendedconfirmed",
                "autopatrolled": "is_autopatrolled",
                "rollbacker": "is_rollbacker",
            })
        )

    print("Loading revisions for first edit timestamps + WV adoption ...")
    users_df = load_revisions_info(revisions_parquet)

    if users_df.empty:
        final = user_attrs.copy()
        if "user_id" not in final.columns:
            final["user_id"] = pd.Series(dtype="Int64")
        final["user_name"] = None
        final["first_edit_timestamp"] = pd.NaT
        final["is_wv_adopter"] = 0
    else:
        final = users_df.merge(user_attrs, on="user_id", how="left")

    for col in [
        "is_sysop",
        "is_bot",
        "is_extendedconfirmed",
        "is_autopatrolled",
        "is_rollbacker",
    ]:
        if col not in final.columns:
            final[col] = 0
        final[col] = final[col].fillna(0).astype(int)

    final["is_wv_adopter"] = final["is_wv_adopter"].fillna(0).astype(int)

    print(f"Saving attributes to {output_parquet} ...")
    final.to_parquet(output_parquet, index=False, compression="zstd")
    print("Done! ✅")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--user-groups-sql",
        required=True,
        help="Path to kowiki-YYYYMMDD-user_groups.sql"
    )
    ap.add_argument(
        "--revisions-parquet",
        required=True,
        help="Path to revisions_with_wikivault.parquet"
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output parquet path"
    )

    args = ap.parse_args()

    build_user_attributes(
        user_groups_sql=args.user_groups_sql,
        revisions_parquet=args.revisions_parquet,
        output_parquet=args.output,
    )