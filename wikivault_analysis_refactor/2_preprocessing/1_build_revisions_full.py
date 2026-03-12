import argparse
import glob
import os

import mwxml
import pyarrow as pa
import pyarrow.parquet as pq


def iter_dump_files(input_dir):
    patterns = [
        os.path.join(input_dir, "kowiki-*-pages-meta-history*.xml"),
        os.path.join(input_dir, "kowiki-*-pages-meta-history*.xml-*")
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    return sorted(set(files))


def build_revisions_parquet(input_dir, output_path, batch_size=50000):

    files = iter_dump_files(input_dir)
    if not files:
        raise FileNotFoundError(f"No pages-meta-history XML files found in {input_dir}")

    schema = pa.schema([
        ("page_id", pa.int64()),
        ("page_title", pa.string()),
        ("namespace", pa.int32()),
        ("rev_id", pa.int64()),
        ("parent_id", pa.int64()),
        ("timestamp", pa.timestamp("s")),
        ("minor", pa.bool_()),
        ("user_id", pa.int64()),
        ("user_text", pa.string()),
        ("comment", pa.string()),
        ("bytes", pa.int64()),
        ("sha1", pa.string()),
        ("model", pa.string()),
        ("format", pa.string()),
        ("text_len", pa.int64()),
    ])

    writer = None
    rows = []

    for path in files:
        print(f"Processing {path}")

        with open(path, "rb") as f:
            for page in mwxml.Dump.from_file(f):
                for rev in page:

                    user_id = getattr(rev.user, "id", None) if rev.user else None
                    user_text = getattr(rev.user, "text", None) if rev.user else None

                    rows.append({
                        "page_id": page.id,
                        "page_title": page.title,
                        "namespace": page.namespace,
                        "rev_id": rev.id,
                        "parent_id": rev.parent_id,
                        "timestamp": rev.timestamp,
                        "minor": getattr(rev, "minor", False),
                        "user_id": user_id,
                        "user_text": user_text,
                        "comment": rev.comment,
                        "bytes": rev.bytes,
                        "sha1": rev.sha1,
                        "model": rev.model,
                        "format": rev.format,
                        "text_len": len(rev.text or ""),
                    })

                    if len(rows) >= batch_size:

                        table = pa.Table.from_pylist(rows, schema=schema)

                        if writer is None:
                            writer = pq.ParquetWriter(output_path, schema)

                        writer.write_table(table)
                        rows = []

    if rows:
        table = pa.Table.from_pylist(rows, schema=schema)
        if writer is None:
            writer = pq.ParquetWriter(output_path, schema)
        writer.write_table(table)

    if writer:
        writer.close()

if __name__ == "__main__":

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing extracted pages-meta-history XML files"
    )

    ap.add_argument(
        "--output",
        required=True,
        help="Output parquet path"
    )

    args = ap.parse_args()

    build_revisions_parquet(
        input_dir=args.input_dir,
        output_path=args.output,
    )