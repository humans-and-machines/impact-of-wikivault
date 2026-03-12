import pandas as pd
import pickle
import argparse

def load_target_en_page_ids(
      page_attr_path: str,
      output_path: str
    ) -> set:
  df = pd.read_parquet(
      page_attr_path,
      columns=["page_namespace", "en_page_id"]
  )

  target_ids = set(
      df[df["page_namespace"] == 0]["en_page_id"]
      .dropna()
      .astype(int)
  )

  with open(output_path, "wb") as f:
      pickle.dump(target_ids, f)

  print("saved target ids:", len(target_ids))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--page-attr-parquet", required=True, help="Input page attributes parquet")
    ap.add_argument("--output", required=True, help="Output pickle path")
    args = ap.parse_args()

    load_target_en_page_ids(
        page_attr_path=args.page_attr_parquet,
        output_path=args.output,
    )
