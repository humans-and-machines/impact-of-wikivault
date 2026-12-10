#!/usr/bin/env python3
"""Build regression covariates for the existing-page and created-page matches.

Use non-bot namespace 0 revisions on pages marked non-redirect in page_attributes.
Merge each output into its corresponding regression panel on pair_id, treated,
and page_id with validate="many_to_one".
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parents[3] / "data"
QUASI = DATA / "3_analysis" / "quasi_exp"
KEYS = ["pair_id", "treated", "page_id"]
REVISION = ["rev_id", "timestamp", "user_id"]
SCHEMA = pa.schema([
    ("pair_id", pa.int64()),
    ("treated", pa.int64()),
    ("page_id", pa.int64()),
    ("anchor_rev_id", pa.int64()),
    ("anchor_timestamp", pa.timestamp("ns", tz="UTC")),
    ("editor_user_id", pa.int64()),
    ("editor_prior_edits", pa.int64()),
    ("editor_edit_number", pa.int64()),
])


def load_matches(path, *, created):
    week = "created_week" if created else "event_week"
    page_columns = ["control_page_id", "treated_page_id"]
    columns = [week, *page_columns]
    if created:
        columns.append("pair_id")
    pairs = pd.read_parquet(path, columns=columns)
    if not created:
        # The existing-page DiD builder assigns pair IDs in parquet row order.
        pairs["pair_id"] = np.arange(len(pairs))
    pairs[week] = pd.to_datetime(pairs[week], utc=True)
    pages = pd.concat([
        pairs[["pair_id", week, column]]
        .rename(columns={week: "anchor_week", column: "page_id"})
        .assign(treated=treated)
        for treated, column in enumerate(page_columns)
    ], ignore_index=True)
    if pages[KEYS + ["anchor_week"]].isna().any().any() or pages.duplicated(KEYS).any():
        raise ValueError(f"Invalid match keys or anchor weeks in {path}")
    return pages


def eligible_revisions(path, page_ids, columns, *, user_ids=None):
    columns = list(dict.fromkeys(["page_id", "namespace", "is_bot", *columns]))
    for batch in pq.ParquetFile(path).iter_batches(columns=columns):
        frame = batch.to_pandas(types_mapper=pd.ArrowDtype)
        mask = (
            frame["namespace"].eq(0)
            & ~frame["is_bot"].fillna(False).astype(bool)
            & frame["page_id"].isin(page_ids)
        )
        if user_ids is not None:
            mask &= frame["user_id"].isin(user_ids)
        selected = frame.loc[mask].dropna(subset=["rev_id", "timestamp"])
        if not selected.empty:
            selected["timestamp"] = pd.to_datetime(selected["timestamp"], utc=True)
            yield selected


def find_anchors(revisions, matches, *, created):
    candidates = matches.merge(revisions, on="page_id", how="inner")
    timestamps = candidates["timestamp"]
    in_week = timestamps.ge(candidates["anchor_week"]) & timestamps.lt(
        candidates["anchor_week"] + pd.Timedelta(days=7)
    )
    if created:
        eligible = candidates["parent_id"].fillna(0).eq(0)
    else:
        treated = candidates["treated"].eq(1)
        eligible = ~treated | candidates["is_wikivault"].fillna(False).astype(bool)
    first = (
        candidates.loc[in_week & eligible, KEYS + REVISION]
        .sort_values(["timestamp", "rev_id"])
        .drop_duplicates(KEYS)
    )
    return matches[KEYS].merge(first, on=KEYS, how="left", validate="one_to_one")


def edit_counts(path, page_ids, anchors):
    users = anchors.loc[anchors["user_id"].gt(0), "user_id"].unique()
    history = pd.concat([
        pd.DataFrame(columns=REVISION).astype({
            "rev_id": "int64", "user_id": "int64", "timestamp": "datetime64[ns, UTC]"
        }),
        *(frame[REVISION] for frame in eligible_revisions(
            path, page_ids, REVISION, user_ids=users
        )),
    ], ignore_index=True)
    history = history.drop_duplicates("rev_id").sort_values(["timestamp", "rev_id"])
    history["editor_prior_edits"] = history.groupby("user_id", sort=False).cumcount()
    counts = history[["rev_id", "editor_prior_edits"]].astype("Int64")
    return counts


def save_output(anchors, counts, path):
    output = anchors.merge(counts, on="rev_id", how="left", validate="many_to_one")
    output["editor_edit_number"] = output["editor_prior_edits"] + 1
    output = output.rename(columns={
        "rev_id": "anchor_rev_id",
        "timestamp": "anchor_timestamp",
        "user_id": "editor_user_id",
    }).sort_values(KEYS)
    table = pa.Table.from_pandas(output, schema=SCHEMA, preserve_index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    reference = pq.read_schema(path) if path.exists() else SCHEMA
    with TemporaryDirectory(dir=path.parent) as temp_dir:
        staged = Path(temp_dir) / path.name
        pq.write_table(table, staged, compression="zstd")
        if not pq.read_schema(staged).equals(reference, check_metadata=False):
            raise ValueError(f"Output schema differs from reference for {path}")
        staged.replace(path)
    print(f"{path} ({len(output):,} rows)")
    missing = output.groupby("treated")[["anchor_rev_id", "editor_prior_edits"]].agg(
        lambda column: column.isna().sum()
    )
    print(f"Missing values by treated flag\n{missing.to_string()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revisions", type=Path, default=DATA / "2_canonical/revisions.parquet")
    parser.add_argument("--page-attributes", type=Path,
                        default=DATA / "2_canonical/page_attributes.parquet")
    parser.add_argument("--existing-matches", type=Path, default=QUASI / "binary"
                        / "matched_pairs_binary_caliper_p075_post12_week0_edit.parquet")
    parser.add_argument("--created-matches", type=Path, default=QUASI / "wv_created"
                        / "wv_created_exact_matched_pairs.parquet")
    parser.add_argument("--output-dir", type=Path, default=QUASI / "editor_seniority")
    args = parser.parse_args()

    pages = pd.read_parquet(args.page_attributes, columns=["page_id", "page_is_redirect"])
    page_ids = pd.Index(pages.loc[pages["page_is_redirect"].eq(0), "page_id"].dropna().unique())
    existing = load_matches(args.existing_matches, created=False)
    created = load_matches(args.created_matches, created=True)
    matched_ids = page_ids.intersection(pd.concat([existing["page_id"], created["page_id"]]))
    revision_columns = [*REVISION, "parent_id", "is_wikivault"]
    candidates = list(eligible_revisions(args.revisions, matched_ids, revision_columns))
    revisions = pd.concat(candidates, ignore_index=True) if candidates else pd.DataFrame(
        columns=["page_id", *revision_columns]
    )
    existing_anchors = find_anchors(revisions, existing, created=False)
    created_anchors = find_anchors(revisions, created, created=True)
    counts = edit_counts(
        args.revisions, page_ids, pd.concat([existing_anchors, created_anchors])
    )
    save_output(existing_anchors, counts, args.output_dir / "existing_week0_editor_seniority.parquet")
    save_output(created_anchors, counts, args.output_dir / "created_editor_seniority.parquet")


if __name__ == "__main__":
    main()
