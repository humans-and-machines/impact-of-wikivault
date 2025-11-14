import pandas as pd
from ast import literal_eval

def build_editor_dataset(
    rev_with_tags_csv,
    deploy_date,               
    output_csv,
    date_offset_month=3,
    include_revert_tags=("mw-rollback", "mw-reverted", "mw-undo", "mw-manual-revert", "app-undo"),
):

    df = pd.read_csv(rev_with_tags_csv, low_memory=False)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    def _to_list(x):
        if isinstance(x, list):
            return x
        if pd.isna(x):
            return []
        try:
            v = literal_eval(x)
            return v if isinstance(v, list) else []
        except Exception:
            return []
    df["ctd_name"] = df["ctd_name"].apply(_to_list)


    if "user_id" not in df.columns:
        raise ValueError("revisions_with_tags CSV에 user_id 컬럼이 없습니다.")
    df["user_id"] = df["user_id"].astype("Float64")
    df["user_id"] = df["user_id"].fillna(-1).astype("Int64")

    start_date = df["timestamp"].min()
    df["week"] = ((df["timestamp"] - start_date).dt.days // 7).astype(int)

    df["is_created"] = df["parent_id"].isna()

    revert_set = set(include_revert_tags)
    df["is_revert"] = df["ctd_name"].apply(lambda tags: any(t in revert_set for t in tags))
    df["is_wikivault"] = df["ctd_name"].apply(lambda tags: ("wikivault" in tags))


    weekly_stats = (
        df.groupby(["user_id", "week"], as_index=False)
          .agg(
              edits=("rev_id", "count"),
              pages_created=("is_created", "sum"),
              reverts=("is_revert", "sum"),
              wikivault=("is_wikivault", "sum"),
          )
    )

    user_first_edit = (
        df.groupby("user_id", as_index=False)["timestamp"].min()
          .rename(columns={"timestamp": "first_edit"})
    )


    cutoff = pd.to_datetime(deploy_date, utc=True) - pd.DateOffset(months=date_offset_month)
    pre_df = df[df["timestamp"] < cutoff]

    if not pre_df.empty:
        pre_weekly = (
            pre_df.groupby(["user_id", "week"], as_index=False)
                  .agg(
                      edits=("rev_id", "count"),
                      pages_created=("is_created", "sum"),
                      reverts=("is_revert", "sum"),
                  )
        )
        user_pre_avg = (
            pre_weekly.groupby("user_id", as_index=False)
                      .agg(
                          avg_edits_pre=("edits", "mean"),
                          avg_pages_pre=("pages_created", "mean"),
                          avg_reverts_pre=("reverts", "mean"),
                      )
        )
    else:
        user_pre_avg = pd.DataFrame(columns=["user_id","avg_edits_pre","avg_pages_pre","avg_reverts_pre"])
        user_pre_avg[["avg_edits_pre","avg_pages_pre","avg_reverts_pre"]] = user_pre_avg.get(
            ["avg_edits_pre","avg_pages_pre","avg_reverts_pre"], pd.DataFrame()
        ).fillna(0)

    final = (
        weekly_stats
        .merge(user_first_edit, on="user_id", how="left")
        .merge(user_pre_avg, on="user_id", how="left")
        .sort_values(["user_id", "week"])
        .reset_index(drop=True)
    )

    for c in ["avg_edits_pre", "avg_pages_pre", "avg_reverts_pre"]:
        if c in final.columns:
            final[c] = final[c].fillna(0)

    final.to_csv(output_csv, index=False)
    print("✅ Dataset saved:", output_csv)


if __name__ == "__main__":
    build_editor_dataset(
        rev_with_tags_csv="../dumps/revisions_with_tags2.csv",
        deploy_date="2025-04-30",                 
        output_csv="../dumps/editor_level_stats2.csv",
        date_offset_month=3,
    )
