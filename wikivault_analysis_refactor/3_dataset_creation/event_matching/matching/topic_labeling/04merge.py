import pandas as pd
from pathlib import Path

# ============================================================
# 1. Feature table merge
# ============================================================

feature_paths = sorted(
    Path("data/3_analysis/quasi_exp/wv_created").glob(
        "control_page_topic_shard_*/control_page_topic_feature_table.parquet"
    )
)

feature_dfs = [pd.read_parquet(p) for p in feature_paths]

feature_df = pd.concat(feature_dfs, ignore_index=True)

print("\n=== FEATURE TABLE ===")
print("rows:", len(feature_df))
print("unique page_ids:", feature_df["page_id"].nunique())
print("duplicates:", len(feature_df) - feature_df["page_id"].nunique())

feature_df = feature_df.drop_duplicates("page_id")

print("\nAfter dedup:")
print("rows:", len(feature_df))
print("unique page_ids:", feature_df["page_id"].nunique())

feature_out = (
    "data/3_analysis/quasi_exp/wv_created_control_page_topic_feature_table.parquet"
)

feature_df.to_parquet(feature_out, index=False)

print("\nSaved feature table:")
print(feature_out)

# ============================================================
# 2. Long topic table merge
# ============================================================

long_paths = sorted(
    Path("data/3_analysis/quasi_exp/wv_created").glob(
        "control_page_topic_shard_*/control_page_topic_long.parquet"
    )
)

long_dfs = [pd.read_parquet(p) for p in long_paths]

long_df = pd.concat(long_dfs, ignore_index=True)

print("\n=== LONG TABLE ===")
print("rows:", len(long_df))
print("unique page_ids:", long_df["page_id"].nunique())

# sanity check
dup_long = long_df.duplicated(
    subset=["page_id", "topic"]
).sum()

print("duplicate (page_id, topic):", dup_long)

long_out = (
    "data/3_analysis/quasi_exp/wv_created_control_page_topic_long.parquet"
)

long_df.to_parquet(long_out, index=False)

print("\nSaved long table:")
print(long_out)

# ============================================================
# 3. Coverage sanity check
# ============================================================

print("\n=== Topic coverage ===")
print(
    feature_df["topic_api_ok"]
    .value_counts(dropna=False)
)

print("\n=== Top macro distribution ===")
print(
    feature_df["top_macro_topic"]
    .value_counts(normalize=True, dropna=False)
)