import datetime
import pandas as pd
import io
import argparse

def add_weekidx_to_revisions(edit_history_path: str, output_path: str):
  revision_df = pd.read_parquet(edit_history_path)
  wv_deploy_date = datetime.datetime(2025, 5, 1)

  # start_date = wv_deploy_date - pd.DateOffset(months=10)
  # end_date = wv_deploy_date + pd.DateOffset(months=10)

  if not pd.api.types.is_datetime64_any_dtype(revision_df['timestamp']):
      revision_df['timestamp'] = pd.to_datetime(revision_df['timestamp'])

  # revision_df = revision_df[(revision_df['timestamp'] >= start_date) & (revision_df['timestamp'] <= end_date)]

  revision_df['week'] = revision_df['timestamp'].dt.to_period('M').apply(lambda r: r.start_time)

  revision_df['week_offset'] = ((revision_df['week'] - wv_deploy_date).dt.days // 7)
  
  print(f"Saving to: {output_path}")
  revision_df.to_parquet(output_path, index=False)

  print("Done! ✅")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--edit-history-path", required=True, help="Path to revisions_full.parquet")
    ap.add_argument("--output-path", required=True, help="Path to save the output parquet file")
    args = ap.parse_args()

    add_weekidx_to_revisions(args.edit_history_path, args.output_path)
