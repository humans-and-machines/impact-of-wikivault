#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Production pipeline for ko wiki pageviews with date completeness guarantees.

Policy:
1) Process pageviews day-by-day
2) Retry failed hours for each day
3) Write one daily parquet per date only when the date is complete
4) Write empty daily parquet if a date is complete but filtered rows are zero
5) Record daily status for every expected date
6) Record failed-hour logs with structured error info
7) Build monthly parquet only when every expected date in that month is complete

Output structure:
output_dir/
  daily/
    2025-02-01.parquet
    2025-02-02.parquet
    ...
  monthly/
    2025-02.parquet
    2025-03.parquet
    ...
  manifests/
    daily_status.parquet
    failed_hours.parquet
    monthly_status.parquet
  logs/
    pipeline.log
  cache/
    pageviews-YYYYMMDD-HH0000.gz   (only if --keep-hourly)

Example:
python 1_data_fetching/get_pageview_data.py \
  --start-date 2025-02-01 \
  --end-date 2026-02-03 \
  --output-dir /path/to/data/preprocessed/pageviews/202602 \
  --cache-dir /path/to/tmp/pageviews_cache
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import shutil
import sys
import urllib.request
import time
import random
from collections import defaultdict
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple
from urllib.error import HTTPError, URLError

import pandas as pd

BASE_URL = "https://dumps.wikimedia.org/other/pageviews"

DAILY_COLUMNS = ["day", "title", "views"]
DAILY_STATUS_COLUMNS = [
    "day",
    "month",
    "expected_hours",
    "successful_hours",
    "failed_hours",
    "retry_rounds_used",
    "rows_written",
    "total_views",
    "status",
    "is_complete_day",
    "daily_parquet_path",
    "error_summary",
    "processed_at",
]
FAILED_HOURS_COLUMNS = [
    "day",
    "hour",
    "ts",
    "filename",
    "url",
    "error_type",
    "error_message",
    "retry_round",
    "logged_at",
]
MONTHLY_STATUS_COLUMNS = [
    "month",
    "expected_days",
    "complete_days",
    "incomplete_days",
    "missing_days",
    "status",
    "is_complete_month",
    "rows_written",
    "total_views",
    "monthly_parquet_path",
    "error_summary",
    "processed_at",
]


# =============================================================================
# Logging
# =============================================================================
def setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("pageviews_pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    return logger


# =============================================================================
# Time helpers
# =============================================================================
def parse_date(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%d")


def iter_days(start_date: str, end_date: str) -> Iterable[datetime]:
    start = parse_date(start_date)
    end = parse_date(end_date)
    if end < start:
        raise ValueError("end-date must be >= start-date")

    current = start
    while current <= end:
        yield current
        current += timedelta(days=1)


def iter_hours_for_day(day_dt: datetime) -> Iterable[datetime]:
    for hour in range(24):
        yield day_dt.replace(hour=hour, minute=0, second=0, microsecond=0)


def hourly_filename(ts: datetime) -> str:
    return f"pageviews-{ts:%Y%m%d}-{ts:%H}0000.gz"


def hourly_url(ts: datetime, base_url: str) -> str:
    return f"{base_url}/{ts:%Y}/{ts:%Y-%m}/{hourly_filename(ts)}"


def day_str(day_dt: datetime) -> str:
    return day_dt.strftime("%Y-%m-%d")


def month_str(day_dt: datetime) -> str:
    return day_dt.strftime("%Y-%m")


# =============================================================================
# Download + validation
# =============================================================================
def validate_gzip_integrity(gz_path: Path) -> bool:
    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fin:
            for _ in fin:
                pass
        return True
    except Exception:
        return False


def validate_dump_has_text(gz_path: Path, min_lines: int = 1) -> bool:
    try:
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fin:
            count = 0
            for _ in fin:
                count += 1
                if count >= min_lines:
                    return True
        return False
    except Exception:
        return False


def download_file(url: str, out_path: Path) -> Optional[int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "ko-wiki-pageviews-pipeline/1.0 (research use)"
        },
    )

    with urllib.request.urlopen(req, timeout=60) as response, open(out_path, "wb") as fout:
        content_length = response.headers.get("Content-Length")
        expected_size = int(content_length) if content_length else None
        shutil.copyfileobj(response, fout)

    return expected_size

def ensure_download(
    url: str,
    out_path: Path,
    retries: int,
    logger: logging.Logger,
) -> None:
    if out_path.exists() and validate_gzip_integrity(out_path) and validate_dump_has_text(out_path):
        return

    last_error: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            expected_size = download_file(url, out_path)
            actual_size = out_path.stat().st_size
            size_ok = expected_size is None or actual_size == expected_size
            gzip_ok = validate_gzip_integrity(out_path)
            text_ok = validate_dump_has_text(out_path)

            if size_ok and gzip_ok and text_ok:
                return

            reasons = []
            if not size_ok:
                reasons.append(f"size mismatch expected={expected_size} actual={actual_size}")
            if not gzip_ok:
                reasons.append("gzip integrity check failed")
            if not text_ok:
                reasons.append("dump appears empty or unreadable")
            last_error = RuntimeError("; ".join(reasons))

        except (URLError, HTTPError, OSError, RuntimeError) as e:
            last_error = e

        if out_path.exists():
            out_path.unlink(missing_ok=True)

        wait_s = min(2 ** attempt, 30) + random.uniform(0, 1)
        logger.warning(
            f"download retry {attempt}/{retries} failed for {out_path.name}: {last_error}; "
            f"sleeping {wait_s:.1f}s before retry"
        )
        time.sleep(wait_s)

    raise RuntimeError(f"Failed to download valid file: {out_path.name}; {last_error}")

# =============================================================================
# Parsing
# =============================================================================
def process_one_dump(
    gz_path: Path,
    project_keys: Set[str],
    target_titles: Optional[Set[str]] = None,
) -> Dict[str, int]:
    """
    Hourly pageviews dump format:
      project page_title view_count response_bytes

    Example project keys often look like:
      ko.wikipedia
      ko.m.wikipedia

    We keep namespace-0-like titles using a simple ':' exclusion rule.
    If you want a more exact namespace filter, do it later against page metadata.
    """
    acc: Dict[str, int] = defaultdict(int)

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            parts = line.rstrip("\n").split(" ")
            if len(parts) < 3:
                continue

            project = parts[0]
            if project not in project_keys:
                continue

            title = parts[1]

            # Approximate namespace-0 filter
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

    return dict(acc)


# =============================================================================
# Filesystem helpers
# =============================================================================
def ensure_output_dirs(output_dir: Path) -> Dict[str, Path]:
    daily_dir = output_dir / "daily"
    monthly_dir = output_dir / "monthly"
    manifests_dir = output_dir / "manifests"
    logs_dir = output_dir / "logs"

    for p in [daily_dir, monthly_dir, manifests_dir, logs_dir]:
        p.mkdir(parents=True, exist_ok=True)

    return {
        "daily": daily_dir,
        "monthly": monthly_dir,
        "manifests": manifests_dir,
        "logs": logs_dir,
    }


def load_optional_parquet(path: Path, columns: List[str]) -> pd.DataFrame:
    if path.exists():
        df = pd.read_parquet(path)
        for c in columns:
            if c not in df.columns:
                df[c] = pd.NA
        return df[columns].copy()
    return pd.DataFrame(columns=columns)


def save_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def daily_parquet_path(daily_dir: Path, day: str) -> Path:
    return daily_dir / f"{day}.parquet"


def monthly_parquet_path(monthly_dir: Path, month: str) -> Path:
    return monthly_dir / f"{month}.parquet"


# =============================================================================
# Manifest models
# =============================================================================
@dataclass
class FailedHourRecord:
    day: str
    hour: int
    ts: str
    filename: str
    url: str
    error_type: str
    error_message: str
    retry_round: int
    logged_at: str


@dataclass
class DailyStatusRecord:
    day: str
    month: str
    expected_hours: int
    successful_hours: int
    failed_hours: int
    retry_rounds_used: int
    rows_written: int
    total_views: int
    status: str
    is_complete_day: bool
    daily_parquet_path: str
    error_summary: str
    processed_at: str


@dataclass
class MonthlyStatusRecord:
    month: str
    expected_days: int
    complete_days: int
    incomplete_days: int
    missing_days: str
    status: str
    is_complete_month: bool
    rows_written: int
    total_views: int
    monthly_parquet_path: str
    error_summary: str
    processed_at: str


# =============================================================================
# Per-day processing
# =============================================================================
def process_single_hour(
    ts: datetime,
    cache_dir: Path,
    base_url: str,
    download_retries: int,
    project_keys: Set[str],
    target_titles: Optional[Set[str]],
    keep_hourly: bool,
    logger: logging.Logger,
) -> Dict[str, int]:
    filename = hourly_filename(ts)
    url = hourly_url(ts, base_url)
    file_path = cache_dir / filename

    ensure_download(url, file_path, retries=download_retries, logger=logger)
    views_by_title = process_one_dump(
        file_path,
        project_keys=project_keys,
        target_titles=target_titles,
    )

    if not keep_hourly:
        file_path.unlink(missing_ok=True)

    return views_by_title


def write_daily_file(
    day: str,
    views_by_title: Dict[str, int],
    daily_dir: Path,
) -> Tuple[Path, int, int]:
    out_path = daily_parquet_path(daily_dir, day)

    if views_by_title:
        rows = [(day, title, int(views)) for title, views in views_by_title.items()]
        df = pd.DataFrame(rows, columns=DAILY_COLUMNS)
        df = df.sort_values(["day", "title"]).reset_index(drop=True)
        rows_written = len(df)
        total_views = int(df["views"].sum())
    else:
        df = pd.DataFrame(columns=DAILY_COLUMNS)
        rows_written = 0
        total_views = 0

    save_parquet(df, out_path)
    return out_path, rows_written, total_views


def process_one_day(
    day_dt: datetime,
    cache_dir: Path,
    base_url: str,
    download_retries: int,
    day_retry_rounds: int,
    project_keys: Set[str],
    target_titles: Optional[Set[str]],
    keep_hourly: bool,
    daily_dir: Path,
    logger: logging.Logger,
) -> Tuple[DailyStatusRecord, List[FailedHourRecord]]:
    day = day_str(day_dt)
    month = month_str(day_dt)
    hours = list(iter_hours_for_day(day_dt))

    logger.info(f"start day={day}")

    day_acc: Dict[str, int] = defaultdict(int)
    remaining_hours = hours.copy()
    failed_records: List[FailedHourRecord] = []
    retry_rounds_used = 0

    # retry_round = 0 means first attempt
    for retry_round in range(0, day_retry_rounds + 1):
        if not remaining_hours:
            break

        current_failures: List[datetime] = []
        success_count_this_round = 0

        logger.info(f"day={day} retry_round={retry_round} processing_hours={len(remaining_hours)}")

        for ts in remaining_hours:
            try:
                hour_views = process_single_hour(
                    ts=ts,
                    cache_dir=cache_dir,
                    base_url=base_url,
                    download_retries=download_retries,
                    project_keys=project_keys,
                    target_titles=target_titles,
                    keep_hourly=keep_hourly,
                    logger=logger,
                )
                for title, views in hour_views.items():
                    day_acc[title] += views
                success_count_this_round += 1

            except Exception as e:
                current_failures.append(ts)
                failed_records.append(
                    FailedHourRecord(
                        day=day,
                        hour=int(ts.strftime("%H")),
                        ts=ts.strftime("%Y-%m-%d %H:%M:%S"),
                        filename=hourly_filename(ts),
                        url=hourly_url(ts, base_url),
                        error_type=type(e).__name__,
                        error_message=str(e),
                        retry_round=retry_round,
                        logged_at=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
                    )
                )
                logger.error(f"day={day} hour={ts:%H}:00 failed on retry_round={retry_round}: {e}")

        retry_rounds_used = retry_round
        remaining_hours = current_failures

        logger.info(
            f"day={day} retry_round={retry_round} "
            f"succeeded={success_count_this_round} failed={len(current_failures)}"
        )

    successful_hours = 24 - len(remaining_hours)
    failed_hours = len(remaining_hours)
    is_complete_day = failed_hours == 0
    processed_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

    if is_complete_day:
        out_path, rows_written, total_views = write_daily_file(
            day=day,
            views_by_title=dict(day_acc),
            daily_dir=daily_dir,
        )
        if rows_written == 0:
            status = "success_empty"
            error_summary = ""
        else:
            status = "success"
            error_summary = ""
        daily_path_str = str(out_path)
    else:
        rows_written = 0
        total_views = 0
        status = "failed"
        daily_path_str = ""
        last_failures = [r for r in failed_records if r.retry_round == retry_rounds_used]
        if last_failures:
            error_summary = json.dumps(
                [
                    {
                        "hour": r.hour,
                        "error_type": r.error_type,
                        "error_message": r.error_message,
                    }
                    for r in last_failures
                ],
                ensure_ascii=False,
            )
        else:
            error_summary = "Unknown failure"

    record = DailyStatusRecord(
        day=day,
        month=month,
        expected_hours=24,
        successful_hours=successful_hours,
        failed_hours=failed_hours,
        retry_rounds_used=retry_rounds_used,
        rows_written=rows_written,
        total_views=total_views,
        status=status,
        is_complete_day=is_complete_day,
        daily_parquet_path=daily_path_str,
        error_summary=error_summary,
        processed_at=processed_at,
    )

    logger.info(
        f"end day={day} status={status} successful_hours={successful_hours} "
        f"failed_hours={failed_hours} rows_written={rows_written} total_views={total_views}"
    )

    return record, failed_records


# =============================================================================
# Monthly build
# =============================================================================
def build_monthly_outputs(
    start_date: str,
    end_date: str,
    daily_status_df: pd.DataFrame,
    daily_dir: Path,
    monthly_dir: Path,
    logger: logging.Logger,
) -> pd.DataFrame:
    records: List[MonthlyStatusRecord] = []

    all_days = pd.date_range(start=start_date, end=end_date, freq="D")
    months = sorted({d.strftime("%Y-%m") for d in all_days})

    daily_status_map = {}
    if not daily_status_df.empty:
        daily_status_map = daily_status_df.set_index("day").to_dict("index")

    for month in months:
        month_days = [d.strftime("%Y-%m-%d") for d in all_days if d.strftime("%Y-%m") == month]
        expected_days = len(month_days)

        complete_days = 0
        missing_or_incomplete: List[str] = []
        daily_frames: List[pd.DataFrame] = []

        for day in month_days:
            st = daily_status_map.get(day)
            if st is None or not bool(st.get("is_complete_day", False)):
                missing_or_incomplete.append(day)
                continue

            complete_days += 1
            dpath = daily_parquet_path(daily_dir, day)
            if not dpath.exists():
                missing_or_incomplete.append(day)
                complete_days -= 1
                continue

            df = pd.read_parquet(dpath)
            if not df.empty:
                daily_frames.append(df)

        incomplete_days = expected_days - complete_days
        processed_at = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")

        if incomplete_days == 0:
            if daily_frames:
                monthly_df = pd.concat(daily_frames, ignore_index=True)
                monthly_df = monthly_df.sort_values(["day", "title"]).reset_index(drop=True)
            else:
                monthly_df = pd.DataFrame(columns=DAILY_COLUMNS)

            out_path = monthly_parquet_path(monthly_dir, month)
            save_parquet(monthly_df, out_path)

            rows_written = len(monthly_df)
            total_views = int(monthly_df["views"].sum()) if not monthly_df.empty else 0

            record = MonthlyStatusRecord(
                month=month,
                expected_days=expected_days,
                complete_days=complete_days,
                incomplete_days=0,
                missing_days="",
                status="success" if rows_written > 0 else "success_empty",
                is_complete_month=True,
                rows_written=rows_written,
                total_views=total_views,
                monthly_parquet_path=str(out_path),
                error_summary="",
                processed_at=processed_at,
            )
            logger.info(f"monthly built month={month} rows={rows_written} total_views={total_views}")

        else:
            out_path = monthly_parquet_path(monthly_dir, month)
            if out_path.exists():
                out_path.unlink(missing_ok=True)

            record = MonthlyStatusRecord(
                month=month,
                expected_days=expected_days,
                complete_days=complete_days,
                incomplete_days=incomplete_days,
                missing_days=json.dumps(missing_or_incomplete, ensure_ascii=False),
                status="incomplete",
                is_complete_month=False,
                rows_written=0,
                total_views=0,
                monthly_parquet_path="",
                error_summary=f"Monthly parquet not built because {incomplete_days} day(s) were incomplete or missing.",
                processed_at=processed_at,
            )
            logger.warning(
                f"monthly skipped month={month} complete_days={complete_days}/{expected_days} "
                f"missing_or_incomplete={missing_or_incomplete}"
            )

        records.append(record)

    return pd.DataFrame([asdict(r) for r in records], columns=MONTHLY_STATUS_COLUMNS)


# =============================================================================
# Resume / skip logic
# =============================================================================
def should_skip_day(
    day: str,
    existing_daily_status_df: pd.DataFrame,
    force_reprocess: bool,
) -> bool:
    if force_reprocess:
        return False

    if existing_daily_status_df.empty:
        return False

    row = existing_daily_status_df.loc[existing_daily_status_df["day"] == day]
    if row.empty:
        return False

    status = row.iloc[0]["status"]
    is_complete = bool(row.iloc[0]["is_complete_day"])

    return is_complete and status in {"success", "success_empty"}


# =============================================================================
# Main
# =============================================================================
def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--start-date", required=True, help="YYYY-MM-DD inclusive")
    ap.add_argument("--end-date", required=True, help="YYYY-MM-DD inclusive")
    ap.add_argument("--output-dir", required=True, help="Output root directory")
    ap.add_argument("--cache-dir", required=None, help="Directory for hourly gz files")

    ap.add_argument("--base-url", default=BASE_URL, help="Base URL for Wikimedia pageviews")
    ap.add_argument(
        "--projects",
        default="ko,ko.m",
        help="Comma-separated project keys to keep",
    )

    ap.add_argument("--download-retries", type=int, default=3, help="Retries per hourly download")
    ap.add_argument(
        "--day-retry-rounds",
        type=int,
        default=1,
        help="How many extra rounds to retry failed hours for a day",
    )
    ap.add_argument("--keep-hourly", action="store_true", help="Keep downloaded hourly gz files")
    ap.add_argument("--force-reprocess", action="store_true", help="Reprocess days even if already successful")

    ap.add_argument("--target-titles-csv", default=None, help="Optional CSV containing target titles")
    ap.add_argument("--target-title-col", default="title", help="Title column in target-titles-csv")

    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir) if args.cache_dir else output_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    dirs = ensure_output_dirs(output_dir)
    logger = setup_logger(dirs["logs"] / "pipeline.log")

    logger.info("========== pipeline start ==========")
    logger.info(f"start_date={args.start_date} end_date={args.end_date}")
    logger.info(f"output_dir={output_dir}")
    logger.info(f"cache_dir={cache_dir}")

    project_keys = {p.strip() for p in args.projects.split(",") if p.strip()}
    if not project_keys:
        raise ValueError("No valid project keys provided in --projects")
    logger.info(f"project_keys={sorted(project_keys)}")

    target_titles = None
    if args.target_titles_csv:
        target_df = pd.read_csv(args.target_titles_csv)
        if args.target_title_col not in target_df.columns:
            raise ValueError(
                f"Column '{args.target_title_col}' not found in {args.target_titles_csv}. "
                f"Columns: {list(target_df.columns)}"
            )
        target_titles = set(
            target_df[args.target_title_col]
            .dropna()
            .astype(str)
            .str.strip()
            .loc[lambda s: s != ""]
            .tolist()
        )
        logger.info(f"target_titles_loaded={len(target_titles):,}")

    manifests_dir = dirs["manifests"]
    daily_status_path = manifests_dir / "daily_status.parquet"
    failed_hours_path = manifests_dir / "failed_hours.parquet"
    monthly_status_path = manifests_dir / "monthly_status.parquet"

    existing_daily_status_df = load_optional_parquet(daily_status_path, DAILY_STATUS_COLUMNS)
    existing_failed_hours_df = load_optional_parquet(failed_hours_path, FAILED_HOURS_COLUMNS)

    daily_status_records: List[Dict] = []
    failed_hour_records: List[Dict] = []

    # Keep previous records for skipped successful days unless force-reprocess
    existing_daily_status_map = {}
    if not existing_daily_status_df.empty:
        existing_daily_status_map = (
            existing_daily_status_df.sort_values("processed_at")
            .drop_duplicates(subset=["day"], keep="last")
            .set_index("day")
            .to_dict("index")
        )

    for day_dt in iter_days(args.start_date, args.end_date):
        day = day_str(day_dt)

        if should_skip_day(day, existing_daily_status_df, args.force_reprocess):
            logger.info(f"skip day={day} because existing successful daily output already exists")
            daily_status_records.append({"day": day, **existing_daily_status_map[day]})
            continue

        record, day_failed_records = process_one_day(
            day_dt=day_dt,
            cache_dir=cache_dir,
            base_url=args.base_url,
            download_retries=args.download_retries,
            day_retry_rounds=args.day_retry_rounds,
            project_keys=project_keys,
            target_titles=target_titles,
            keep_hourly=args.keep_hourly,
            daily_dir=dirs["daily"],
            logger=logger,
        )

        daily_status_records.append(asdict(record))
        failed_hour_records.extend([asdict(r) for r in day_failed_records])

    # Merge old + new daily status, keeping latest per day
    new_daily_status_df = pd.DataFrame(daily_status_records, columns=["day"] + [c for c in DAILY_STATUS_COLUMNS if c != "day"])
    combined_daily_status_df = pd.concat([existing_daily_status_df, new_daily_status_df], ignore_index=True)
    if not combined_daily_status_df.empty:
        combined_daily_status_df = (
            combined_daily_status_df.sort_values(["day", "processed_at"])
            .drop_duplicates(subset=["day"], keep="last")
            .sort_values("day")
            .reset_index(drop=True)
        )
    combined_daily_status_df = combined_daily_status_df[DAILY_STATUS_COLUMNS]

    # Merge old + new failed-hour logs
    new_failed_hours_df = pd.DataFrame(failed_hour_records, columns=FAILED_HOURS_COLUMNS)
    combined_failed_hours_df = pd.concat([existing_failed_hours_df, new_failed_hours_df], ignore_index=True)
    if not combined_failed_hours_df.empty:
        combined_failed_hours_df = combined_failed_hours_df.sort_values(
            ["day", "hour", "retry_round", "logged_at"]
        ).reset_index(drop=True)
    combined_failed_hours_df = combined_failed_hours_df[FAILED_HOURS_COLUMNS]

    save_parquet(combined_daily_status_df, daily_status_path)
    save_parquet(combined_failed_hours_df, failed_hours_path)

    monthly_status_df = build_monthly_outputs(
        start_date=args.start_date,
        end_date=args.end_date,
        daily_status_df=combined_daily_status_df,
        daily_dir=dirs["daily"],
        monthly_dir=dirs["monthly"],
        logger=logger,
    )
    save_parquet(monthly_status_df, monthly_status_path)

    complete_days = int(combined_daily_status_df["is_complete_day"].fillna(False).sum()) if not combined_daily_status_df.empty else 0
    expected_days = len(list(iter_days(args.start_date, args.end_date)))
    incomplete_days = expected_days - complete_days

    logger.info("========== pipeline done ==========")
    logger.info(f"expected_days={expected_days}")
    logger.info(f"complete_days={complete_days}")
    logger.info(f"incomplete_days={incomplete_days}")
    logger.info(f"daily_status_path={daily_status_path}")
    logger.info(f"failed_hours_path={failed_hours_path}")
    logger.info(f"monthly_status_path={monthly_status_path}")


if __name__ == "__main__":
    main()