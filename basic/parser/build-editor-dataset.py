import pandas as pd

def build_editor_dataset(rev_with_tags_csv, deploy_date, output_csv, date_offset_month=3):
    df = pd.read_csv(rev_with_tags_csv, parse_dates=["timestamp"])

    start_date = df["timestamp"].min()
    df["week"] = ((df["timestamp"] - start_date).dt.days // 7).astype(int)

    df["is_created"] = df["parent_id"].isna()

    df["is_revert"] = df["ctd_name"].apply(lambda tags: "mw-rollback" in tags or "mw-reverted" in tags if isinstance(tags, list) else False)

    df["is_wikivault"] = df["ctd_name"].apply(lambda tags: "wikivault" in tags if isinstance(tags, list) else False)

    weekly_stats = (
        df.groupby(["user_id", "week"])
          .agg(
              edits=("rev_id", "count"),
              pages_created=("is_created", "sum"),
              reverts=("is_revert", "sum"),
              wikivault=("is_wikivault", "sum")
          )
          .reset_index()
    )

    user_first_edit = df.groupby("user_id")["timestamp"].min().rename("first_edit")

    cutoff = pd.to_datetime(deploy_date, utc=True) - pd.DateOffset(months=date_offset_month)
    pre_period = df[df["timestamp"] < cutoff]

    user_pre_avg = (
        pre_period.groupby("user_id")
                  .agg(
                      avg_edits_pre=("rev_id", "count"),
                      avg_pages_pre=("is_created", "mean"),
                      avg_reverts_pre=("is_revert", "mean")
                  )
    )

    user_attributes = pd.concat([user_first_edit, user_pre_avg], axis=1).reset_index()

    final = weekly_stats.merge(user_attributes, on="user_id", how="left")

    final.to_csv(output_csv, index=False)
    print("✅ Dataset saved:", output_csv)

if __name__ == "__main__":
    build_editor_dataset(
        rev_with_tags_csv="../dumps/revisions_with_tags_20251101.csv",
        deploy_date="2025-04-30",
        output_csv="../dumps/editor_level_stats_20251101.csv",
        date_offset_month=3,
    )

