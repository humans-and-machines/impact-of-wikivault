#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import gzip
import pickle
from pathlib import Path

import pandas as pd
from lxml import etree


def strip_tag(tag: str) -> str:
    """Remove XML namespace."""
    if "}" in tag:
        return tag.split("}", 1)[1]
    return tag


def parse_history_file(history_gz_path: Path, target_ids: set[int], verbose_every: int = 100000):
    """
    Parse one enwiki stub-meta-history XML.gz dump and extract
    page creation timestamps for target page_ids.
    """

    rows = []
    page_counter = 0
    matched_counter = 0

    with gzip.open(history_gz_path, "rb") as f:

        context = etree.iterparse(
            f,
            events=("end",),
            huge_tree=True
        )

        for _, elem in context:

            if strip_tag(elem.tag) != "page":
                continue

            page_counter += 1

            if verbose_every and page_counter % verbose_every == 0:
                print(
                    f"[{history_gz_path.name}] processed pages: "
                    f"{page_counter:,} | matched: {matched_counter:,}"
                )

            page_id = None
            is_target = False
            min_ts = None

            for child in elem:

                tag = strip_tag(child.tag)

                # page-level id
                if tag == "id" and page_id is None:
                    try:
                        page_id = int(child.text)
                        is_target = page_id in target_ids
                    except Exception:
                        page_id = None
                        is_target = False

                elif tag == "revision" and is_target:

                    ts = None

                    for r in child:
                        if strip_tag(r.tag) == "timestamp":
                            ts = r.text
                            break

                    if ts is not None:
                        if min_ts is None or ts < min_ts:
                            min_ts = ts

            if is_target and min_ts is not None:
                rows.append((page_id, min_ts))
                matched_counter += 1

            # free memory
            elem.clear()
            while elem.getprevious() is not None:
                del elem.getparent()[0]

    df = pd.DataFrame(
        rows,
        columns=[
            "en_page_id",
            "en_page_creation_timestamp"
        ],
    )

    return df


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--history-gz",
        required=True,
        help="Path to enwiki stub-meta-history XML.gz file",
    )

    ap.add_argument(
        "--target-en-ids-pkl",
        required=True,
        help="Pickle containing set[int] of target en_page_ids",
    )

    ap.add_argument(
        "--output",
        required=True,
        help="Output parquet/csv file",
    )

    ap.add_argument(
        "--verbose-every",
        type=int,
        default=100000,
    )

    args = ap.parse_args()

    history_gz = Path(args.history_gz)
    output_path = Path(args.output)

    print("Loading target page ids...")

    with open(args.target_en_ids_pkl, "rb") as f:
        target_ids = pickle.load(f)

    if not isinstance(target_ids, set):
        raise RuntimeError("Pickle must contain set[int]")

    print(f"Loaded {len(target_ids):,} target ids")

    print(f"Parsing {history_gz.name} ...")

    df = parse_history_file(
        history_gz,
        target_ids,
        args.verbose_every,
    )

    print(f"Matched {len(df):,} pages")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix == ".parquet":
        df.to_parquet(output_path, index=False)
    else:
        df.to_csv(output_path, index=False)

    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()