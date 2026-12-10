#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Annotate revisions parquet with page-level interlink type from langlinks.sql.

Interlink type:
  0 = none
  1 = en_only
  2 = non_en_only
  3 = en_and_non_en

No namespace filtering is applied.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def parse_langlinks_interlink_sets(langlinks_sql_path: Path):
    """
    Parse langlinks.sql and return two sorted numpy arrays:
      - page IDs with at least one English langlink
      - page IDs with at least one non-English langlink
    """
    print(f"Parsing langlinks from {langlinks_sql_path} ...")

    insert_pattern = re.compile(r"INSERT INTO `langlinks` VALUES (.+);")
    tuple_pattern = re.compile(r"\((\d+),'([^']+)','([^']+)'\)")

    en_ids = set()
    non_en_ids = set()

    line_count = 0
    decode_errors = 0

    with open(langlinks_sql_path, "rb") as f:
        for line_bytes in f:
            line_count += 1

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

                if lang == "en":
                    en_ids.add(page_id)
                else:
                    non_en_ids.add(page_id)

            if line_count % 10000 == 0:
                print(
                    f"  processed {line_count:,} lines, "
                    f"en_pages={len(en_ids):,}, non_en_pages={len(non_en_ids):,}"
                )

    en_ids_sorted = np.array(sorted(en_ids), dtype=np.int64)
    non_en_ids_sorted = np.array(sorted(non_en_ids), dtype=np.int64)

    print("Done parsing langlinks.")
    print(f"  decode errors: {decode_errors:,}")
    print(f"  pages with EN interlink: {len(en_ids_sorted):,}")
    print(f"  pages with non-EN interlink: {len(non_en_ids_sorted):,}")

    return en_ids_sorted, non_en_ids_sorted


def annotate_revisions_with_interlinks(
    source_parquet: Path,
    output_parquet: Path,
    en_ids_sorted: np.ndarray,
    non_en_ids_sorted: np.ndarray,
):
    """
    Add only:
      interlink_type
    to source parquet, matched by page_id.

    interlink_type:
      0 = none
      1 = en_only
      2 = non_en_only
      3 = en_and_non_en
    """
    print(f"Annotating revisions parquet: {source_parquet}")
    print(f"Output: {output_parquet}")

    pf = pq.ParquetFile(source_parquet)
    writer = None
    total_rows = 0

    for i, batch in enumerate(pf.iter_batches(batch_size=500_000), start=1):
        table = pa.Table.from_batches([batch])

        if "page_id" not in table.column_names:
            raise KeyError("source parquet must include 'page_id' column")

        page_ids = table["page_id"].to_numpy(zero_copy_only=False)
        page_ids_num = np.array(page_ids, copy=True)

        # robust null handling
        if page_ids_num.dtype == object:
            page_ids_num = np.array(
                [x if x is not None else -1 for x in page_ids_num],
                dtype=np.int64
            )
        elif np.issubdtype(page_ids_num.dtype, np.floating):
            page_ids_num = np.where(np.isnan(page_ids_num), -1, page_ids_num).astype(np.int64)
        else:
            page_ids_num = page_ids_num.astype(np.int64, copy=False)

        has_en = np.isin(page_ids_num, en_ids_sorted, assume_unique=False)
        has_non_en = np.isin(page_ids_num, non_en_ids_sorted, assume_unique=False)

        # 0 = none
        # 1 = en_only
        # 2 = non_en_only
        # 3 = en_and_non_en
        interlink_type = np.select(
            [
                has_en & ~has_non_en,
                ~has_en & has_non_en,
                has_en & has_non_en,
            ],
            [1, 2, 3],
            default=0
        ).astype(np.int8)

        table = table.append_column("interlink_type", pa.array(interlink_type))

        if writer is None:
            writer = pq.ParquetWriter(output_parquet, table.schema, compression="zstd")
        writer.write_table(table)

        total_rows += table.num_rows
        if i % 10 == 0:
            print(f"  batches={i:,}, rows={total_rows:,}")

    if writer is not None:
        writer.close()

    print("Done! ✅")
    print(f"  total rows processed: {total_rows:,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--revisions-parquet",
        required=True,
        help="Path to revisions_full_wvtags_included.parquet"
    )
    ap.add_argument(
        "--langlinks-sql",
        required=True,
        help="Path to kowiki-YYYYMMDD-langlinks.sql"
    )
    ap.add_argument(
        "--output",
        required=True,
        help="Output parquet path"
    )
    args = ap.parse_args()

    revisions_parquet = Path(args.revisions_parquet)
    langlinks_sql = Path(args.langlinks_sql)
    output_parquet = Path(args.output)

    if not revisions_parquet.exists():
        raise FileNotFoundError(f"Missing revisions parquet: {revisions_parquet}")
    if not langlinks_sql.exists():
        raise FileNotFoundError(f"Missing langlinks.sql: {langlinks_sql}")

    output_parquet.parent.mkdir(parents=True, exist_ok=True)

    en_ids_sorted, non_en_ids_sorted = parse_langlinks_interlink_sets(langlinks_sql)
    annotate_revisions_with_interlinks(
        source_parquet=revisions_parquet,
        output_parquet=output_parquet,
        en_ids_sorted=en_ids_sorted,
        non_en_ids_sorted=non_en_ids_sorted,
    )


if __name__ == "__main__":
    main()