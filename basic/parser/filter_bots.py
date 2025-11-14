import pandas as pd

df = pd.read_csv("../dumps/editor_level_stats2.csv")

user_attr = pd.read_csv("../dumps/user_attributes.csv")

df = df.merge(user_attr, on="user_id", how="left")

df_filtered = df[df["is_bot"] != 1]

df_filtered = df_filtered.sort_values(by=["user_id", "week"]).reset_index(drop=True)

print(df_filtered.head())

df_filtered.to_csv("editor_level_bot_filtered2.csv", index=False, encoding="utf-8")

print("✅ 저장 완료: user_activity_filtered.csv")
