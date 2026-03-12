#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Full pipeline for ko wiki pageviews (self-contained, single file):
1) Build hourly URL list for a date range
2) Download each pageviews-YYYYMMDD-HH0000.gz with retry + integrity check
3) Filter by project keys (default: ko,ko.m)
4) Aggregate hourly -> daily (SQLite upsert accumulator)
5) Export daily/monthly Parquet

Example:
conda run -n ko-wiki python 1_data_fetching/get_pageview_data.py \
  --start-date 2026-02-01 \
  --end-date 2026-02-03 \
  --output-dir /path/to/data/preprocessed/pageviews/202602 \
  --cache-dir /path/to/tmp/pageviews_cache
"""

from __future__ import annotations

import argparse
import csv
import gzip
import shutil
import sqlite3
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Set, Tuple
from urllib.error import HTTPError, URLError

import pandas as pd

BASE_URL = "https://dumps.wikimedia.org/other/pageviews"


# =============================================================================
# URL / time helpers
# =============================================================================
def iter_hour_stamps(start_date: str, end_date: str):
    start = datetime.strptime(start_date, "%Y-%m-%d")
    end = datetime.strptime(end_date, "%Y-%m-%d")
    if end < start:
        raise ValueError("end-date must be >= start-date")

    current = start
    while current <= end:
        for hour in range(24):
            yield current.replace(hour=hour, minute=0, second=0, microsecond=0)
        current += timedelta(days=1)


def hourly_filename(ts: datetime) -> str:
    return f"pageviews-{ts:%Y%m%d}-{ts:%H}0000.gz"


def hourly_url(ts: datetime, base_url: str) -> str:
    return f"{base_url}/{ts:%Y}/{ts:%Y-%m}/{hourly_filename(ts)}"


# =============================================================================
# Download + integrity checks
# =============================================================================
def validate_gzip_integrity(gz_path: Path) -> bool:
    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fin:
            for _ in fin:
                pass
        return True
    except Exception:
        return False


def download_file(url: str, out_path: Path) -> Optional[int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, open(out_path, "wb") as fout:
        content_length = response.headers.get("Content-Length")
        expected_size = int(content_length) if content_length else None
        shutil.copyfileobj(response, fout)
    return expected_size


def ensure_download(url: str, out_path: Path, retries: int = 3) -> None:
    if out_path.exists() and validate_gzip_integrity(out_path):
        return

    last_error: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            expected_size = download_file(url, out_path)
            actual_size = out_path.stat().st_size
            size_ok = expected_size is None or actual_size == expected_size
            gzip_ok = validate_gzip_integrity(out_path)
            if size_ok and gzip_ok:
                return

            reason = []
            if not size_ok:
                reason.append(f"size mismatch expected={expected_size:,} actual={actual_size:,}")
            if not gzip_ok:
                reason.append("gzip integrity check failed")
            last_error = RuntimeError("; ".join(reason))
        except (URLError, HTTPError, OSError, RuntimeError) as e:
            last_error = e

        if out_path.exists():
            out_path.unlink(missing_ok=True)
        print(f"download retry {attempt}/{retries} failed: {out_path.name} -> {last_error}")

    raise RuntimeError(f"Failed to download valid file: {out_path.name}; {last_error}")


# =============================================================================
# SQLite accumulator (hourly -> daily)
# =============================================================================
def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA temp_store=MEMORY;")
    conn.execute("PRAGMA cache_size=-200000;")  # ~200MB-ish cache

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS daily_views (
            day   TEXT NOT NULL,
            title TEXT NOT NULL,
            views INTEGER NOT NULL,
            PRIMARY KEY(day, title)
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_daily_views_day ON daily_views(day);")
    conn.commit()
    return conn


def upsert_daily_views(conn: sqlite3.Connection, day: str, views_by_title: Dict[str, int]) -> None:
    if not views_by_title:
        return
    rows = [(day, t, int(v)) for t, v in views_by_title.items() if v]
    conn.executemany(
        """
        INSERT INTO daily_views(day, title, views)
        VALUES (?, ?, ?)
        ON CONFLICT(day, title) DO UPDATE SET views = views + excluded.views
        """,
        rows,
    )
    conn.commit()


# =============================================================================
# Optional loaders (keep for compatibility)
# =============================================================================
def load_target_titles(csv_path: Path, title_col: str = "title") -> Set[str]:
    titles: Set[str] = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or title_col not in reader.fieldnames:
            raise ValueError(f"Column '{title_col}' not found in {csv_path}. Columns: {reader.fieldnames}")
        for row in reader:
            t = (row.get(title_col) or "").strip()
            if t:
                titles.add(t)
    return titles


def load_title_id_map(path: Path, title_col: str = "title", id_col: str = "page_id") -> Dict[str, int]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(path)
    elif suffix == ".tsv":
        df = pd.read_csv(path, sep="\t")
    else:
        df = pd.read_csv(path)

    if title_col not in df.columns or id_col not in df.columns:
        raise ValueError(f"Missing columns in {path}. Need '{title_col}' and '{id_col}'.")

    out: Dict[str, int] = {}
    for t, pid in zip(df[title_col].astype(str), df[id_col]):
        if pd.isna(pid):
            continue
        try:
            out[t] = int(pid)
        except Exception:
            continue
    return out


# =============================================================================
# Parsing hourly dump
# =============================================================================
def _extract_day_from_filename(gz_path: Path) -> str:
    # pageviews-20260201-000000.gz -> '2026-02-01'
    name = gz_path.name
    try:
        ymd = name.split("-")[1]  # '20260201'
        dt = datetime.strptime(ymd, "%Y%m%d")
        return dt.strftime("%Y-%m-%d")
    except Exception as e:
        raise ValueError(f"Cannot parse day from filename: {name}") from e


def process_one_dump(
    gz_path: Path,
    project_keys: Set[str],
    target_titles: Optional[Set[str]] = None,
) -> Tuple[str, Dict[str, int]]:
    """
    Hourly pageviews dump format:
      domain_code page_title view_count response_bytes
    Filter by domain_code in project_keys (e.g., {'ko','ko.m'}).
    Aggregate within this hour into {title: views}.
    """
    day = _extract_day_from_filename(gz_path)
    acc: Dict[str, int] = defaultdict(int)

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            parts = line.rstrip("\n").split(" ")
            if len(parts) < 3:
                continue
            domain = parts[0]
            if domain not in project_keys:
                continue
            title = parts[1]
            # namespace 0 only
            if ":" in title:
                continue
            if target_titles is not None and title not in target_titles:
                continue
            try:
                views = int(parts[2])
            except Exception:
                continue
            if views > 0:
                acc[title] += views

    return day, dict(acc)


# =============================================================================
# Export daily + monthly parquet
# =============================================================================
def export_outputs(
    conn: sqlite3.Connection,
    output_dir: Path,
    title_to_page_id: Optional[Dict[str, int]] = None,
    drop_unmapped: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    daily_df = pd.read_sql_query("SELECT day, title, views FROM daily_views", conn)

    if title_to_page_id is not None:
        daily_df["page_id"] = daily_df["title"].map(title_to_page_id)
        if drop_unmapped:
            daily_df = daily_df[daily_df["page_id"].notna()].copy()
        daily_df["page_id"] = daily_df["page_id"].astype("Int64")

    daily_df.to_parquet(output_dir / "daily_pageviews.parquet", index=False)

    monthly_df = pd.read_sql_query(
        """
        SELECT substr(day, 1, 7) AS month, title, SUM(views) AS views
        FROM daily_views
        GROUP BY month, title
        """,
        conn,
    )

    if title_to_page_id is not None:
        monthly_df["page_id"] = monthly_df["title"].map(title_to_page_id)
        if drop_unmapped:
            monthly_df = monthly_df[monthly_df["page_id"].notna()].copy()
        monthly_df["page_id"] = monthly_df["page_id"].astype("Int64")

    monthly_df.to_parquet(output_dir / "monthly_pageviews.parquet", index=False)


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-date", required=True, help="Start date (YYYY-MM-DD), inclusive")
    ap.add_argument("--end-date", required=True, help="End date (YYYY-MM-DD), inclusive")
    ap.add_argument("--output-dir", required=True, help="Output directory for parquet/sqlite")
    ap.add_argument("--cache-dir", required=True, help="Directory to store/download hourly .gz files")
    ap.add_argument("--base-url", default=BASE_URL, help="Base URL for pageviews dumps")
    ap.add_argument("--projects", default="ko,ko.m", help="Comma-separated project keys (domain_code)")
    ap.add_argument("--retries", type=int, default=3, help="Download retries per file")
    ap.add_argument("--log-every", type=int, default=24, help="Progress logging interval")
    ap.add_argument("--keep-hourly", action="store_true", help="Keep downloaded hourly .gz files")
    ap.add_argument("--sqlite-name", default="tmp_ko_pageviews.sqlite", help="SQLite filename under output-dir")
    ap.add_argument("--target-titles-csv", default=None, help="Optional CSV path containing target titles")
    ap.add_argument("--target-title-col", default="title", help="Column name in target-titles-csv")
    ap.add_argument("--title-id-map", default=None, help="Optional CSV/TSV/Parquet for title->page_id mapping")
    ap.add_argument("--map-title-col", default="title", help="Title column name in title-id-map")
    ap.add_argument("--map-id-col", default="page_id", help="Page id column name in title-id-map")
    ap.add_argument("--drop-unmapped", action="store_true", help="Drop rows whose title is not mapped")
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    project_keys = {p.strip() for p in args.projects.split(",") if p.strip()}
    if not project_keys:
        raise ValueError("No valid project keys provided. Check --projects")
    print(f"project filters: {sorted(project_keys)}")

    target_titles = None
    if args.target_titles_csv:
        target_titles = load_target_titles(Path(args.target_titles_csv), args.target_title_col)
        print(f"target titles loaded: {len(target_titles):,}")

    title_to_page_id = None
    if args.title_id_map:
        title_to_page_id = load_title_id_map(Path(args.title_id_map), args.map_title_col, args.map_id_col)
        print(f"title->page_id mappings loaded: {len(title_to_page_id):,}")

    db_path = output_dir / args.sqlite_name
    conn = init_db(db_path)

    hours = list(iter_hour_stamps(args.start_date, args.end_date))
    total = len(hours)
    print(f"hours to process: {total:,}")

    processed = 0
    failed = 0

    for i, ts in enumerate(hours, start=1):
        filename = hourly_filename(ts)
        file_path = cache_dir / filename
        url = hourly_url(ts, args.base_url)

        try:
            ensure_download(url, file_path, retries=args.retries)
            day, views_by_title = process_one_dump(
                file_path,
                project_keys=project_keys,
                target_titles=target_titles,
            )
            upsert_daily_views(conn, day, views_by_title)
            processed += 1
            if not args.keep_hourly:
                file_path.unlink(missing_ok=True)
        except Exception as e:
            failed += 1
            print(f"ERROR [{filename}]: {e}")

        if args.log_every > 0 and (i % args.log_every == 0 or i == total):
            print(f"processed {i:,}/{total:,} hours")

    export_outputs(
        conn,
        output_dir,
        title_to_page_id=title_to_page_id,
        drop_unmapped=args.drop_unmapped,
    )
    conn.close()

    print("done")
    print(f"processed_hours: {processed:,}, failed_hours: {failed:,}")
    print(f"sqlite cache: {db_path}")


if __name__ == "__main__":
    main()