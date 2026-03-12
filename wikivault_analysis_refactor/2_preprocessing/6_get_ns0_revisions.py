import argparse
from pathlib import Path
import pandas as pd


def filter_ns0_revisions(revisions: pd.DataFrame) -> pd.DataFrame:
    """
    Filter revisions to include only those in namespace 0.
    """
    return revisions[revisions["namespace"] == 0]


def main():
    parser = argparse.ArgumentParser(description="Filter namespace 0 revisions from a parquet file.")
    parser.add_argument(
        "--revisions-parquet",
        required=True,
        help="Path to revisions parquet file"
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to output parquet file"
    )

    args = parser.parse_args()

    revisions_path = Path(args.revisions_parquet)
    output_path = Path(args.output)

    # read parquet
    revisions = pd.read_parquet(revisions_path)

    # filter namespace 0
    ns0_revisions = filter_ns0_revisions(revisions)

    # write parquet
    ns0_revisions.to_parquet(output_path, index=False)


if __name__ == "__main__":
    main()