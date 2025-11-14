import pandas as pd
from ast import literal_eval


df = pd.read_csv("../dumps/revisions_with_tags2.csv")

def safe_list(x):
    if pd.isna(x):
        return []
    try:
        v = literal_eval(x)
        return v if isinstance(v, list) else []
    except Exception:
        return []

df["ctd_name"] = df["ctd_name"].apply(safe_list)

mask = df["ctd_name"].apply(lambda tags: "wikivault" in tags)
wikivault_count = mask.sum()

print(f"wikivault counts: {wikivault_count}")
