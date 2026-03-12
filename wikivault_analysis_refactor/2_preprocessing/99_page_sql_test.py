#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import csv
import io
import argparse


def inspect_page_sql(page_sql_path: str, max_tuples: int = 3):
    shown = 0

    with open(page_sql_path, "r", encoding="utf-8", errors="replace") as f:
        for line_num, line in enumerate(f, start=1):
            if not line.startswith("INSERT INTO"):
                continue

            try:
                values_str = line.split("VALUES", 1)[1].strip().rstrip(";")
            except Exception:
                continue

            tuples = values_str.split("),(")

            for tup_idx, t in enumerate(tuples, start=1):
                t = t.strip("()")

                try:
                    reader = csv.reader(
                        io.StringIO(t),
                        quotechar="'",
                        delimiter=",",
                        escapechar="\\"
                    )
                    parts = next(reader)
                except Exception as e:
                    print(f"\n[parse error] line={line_num}, tuple={tup_idx}, err={e}")
                    continue

                print("\n" + "=" * 80)
                print(f"LINE {line_num}, TUPLE {tup_idx}")
                print(f"NUM FIELDS: {len(parts)}")
                print("-" * 80)

                for i, val in enumerate(parts):
                    print(f"[{i:02d}] {repr(val)}")

                shown += 1
                if shown >= max_tuples:
                    return


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--page-sql", required=True, help="Path to kowiki-YYYYMMDD-page.sql")
    ap.add_argument("--max-tuples", type=int, default=3, help="How many tuples to print")
    args = ap.parse_args()

    inspect_page_sql(args.page_sql, args.max_tuples)