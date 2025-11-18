import pandas as pd
import re
import io
import csv

def safe_int(x):
    x = x.strip()
    if x.upper() == "NULL":
        return None
    try:
        return int(x)
    except ValueError:
        return None

def load_change_tag_def(sql_path):
    """
    change_tag_def.sql에서 INSERT 구문을 찾아 DataFrame으로 변환
    """
    rows = []
    pattern = re.compile(r"\((\d+),'([^']+)',(\d+),(\d+)\)")
    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                matches = pattern.findall(line)
                for m in matches:
                    ctd_id, ctd_name, ctd_user_defined, ctd_count = m
                    rows.append({
                        "ctd_id": int(ctd_id),
                        "ctd_name": ctd_name,
                        "ctd_user_defined": int(ctd_user_defined),
                        "ctd_count": int(ctd_count)
                    })
    return pd.DataFrame(rows)


def load_change_tag(sql_path):
    """
    change_tag.sql에서 INSERT 구문을 DataFrame으로 변환
    구조: (ct_id, ct_rev_id, ..., ct_tag_id, ...)
    """
    rows = []
    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                values_str = line.split("VALUES", 1)[1].strip().rstrip(";")
                tuples = values_str.split("),(")
                for t in tuples:
                    t = t.strip("()")
                    reader = csv.reader(io.StringIO(t), quotechar="'", delimiter=",", escapechar="\\")
                    parts = next(reader)

                    try:
                        ct_id = safe_int(parts[0])
                        rev_id = safe_int(parts[3])
                        tag_id = safe_int(parts[5])  

                        if ct_id is not None and rev_id is not None and tag_id is not None:
                            rows.append({
                                "ct_id": ct_id,
                                "ct_rev_id": rev_id,
                                "ctd_id": tag_id
                            })
                    except Exception as e:
                        print("parsing error:", t, e)

    return pd.DataFrame(rows)

def count_wikivault(change_tag, change_tag_def):

    wikivault_id = change_tag_def.loc[change_tag_def["ctd_name"] == "wikivault", "ctd_id"].values[0]
    print("Wikivault_ID", wikivault_id)

    count = (change_tag["ctd_id"] == wikivault_id).sum()

    print(f"wikivault 태그 등장 횟수 = {count}")


def count_wikivault_array(change_tag, change_tag_def):

    count = change_tag["has_wikivault"].sum()

    print(f"wikivault 태그 등장 횟수 = {count}")


def merge_revisions_with_tags(rev_csv, tag_sql, tag_def_sql, output_csv):
    print("Loading revisions_full.csv ...")
    revisions = pd.read_csv(rev_csv)

    print("Loading change_tag_def.sql ...")

    change_tag_def = load_change_tag_def(tag_def_sql)

    print("Loading change_tag.sql ...")
    change_tag = load_change_tag(tag_sql)

    print("Joining tags ...")
    tags = change_tag.merge(change_tag_def, on="ctd_id", how="left")

    print("Aggregating tags per revision ...") 
    tag_groups = tags.groupby("ct_rev_id")[["ctd_name", "ctd_id"]].agg(list).reset_index()

    tag_groups["has_wikivault"] = tag_groups["ctd_id"].apply(
        lambda ids: 164 in ids if isinstance(ids, list) else False
    )

    count = tag_groups["has_wikivault"].sum()
    print("Wikivault num in tag_groups: ", count)

    print(revisions["rev_id"].dtype)
    print(tag_groups["ct_rev_id"].dtype)

    # revisions["rev_id"] = revisions["rev_id"].astype("Int64")
    # tag_groups["ct_rev_id"] = tag_groups["ct_rev_id"].astype("Int64")

    rev_ids = set(revisions["rev_id"].unique())
    tag_ids = set(tag_groups["ct_rev_id"].unique())

    sample_ids = tag_groups["ct_rev_id"].sample(10).tolist()
    print("샘플 ct_rev_id:", sample_ids)

    print(revisions[revisions["rev_id"].isin(sample_ids)][["rev_id", "page_title"]].head())

    intersection_count = len(rev_ids & tag_ids)
    print("rev_ids:", intersection_count)
    print("Merging with revisions_full.csv ...") 
    merged = revisions.merge(tag_groups, left_on="rev_id", right_on="ct_rev_id", how="left")

    merged["ctd_name"] = merged["ctd_name"].apply(lambda x: x if isinstance(x, list) else [])
    merged["ctd_id"] = merged["ctd_id"].apply(lambda x: x if isinstance(x, list) else [])
    merged["merged_has_wikivault"] = merged["ctd_id"].apply(
        lambda ids: 164 in ids if isinstance(ids, list) else False
    )
    print(merged.head(10))
    count_merged = merged["merged_has_wikivault"].sum()
    print("Wikivault num in merged: ", count_merged)
    print(f"Saving to {output_csv} ...")
    merged.to_csv(output_csv, index=False)

    print("Done!")



if __name__ == "__main__":
    merge_revisions_with_tags(
        rev_csv="../dumps/revisions_full_20251101.csv",
        tag_sql="../dumps/20251101/kowiki-20251101-change_tag.sql",
        tag_def_sql="../dumps/20251101/kowiki-20251101-change_tag_def.sql",
        output_csv="../dumps/revisions_with_tags_20251101.csv"
    )


# def load_change_tag(sql_path):
#     """
#     """
#     rows = []
#     pattern = re.compile(r"\((\d+),(\d+),[^)]*?(\d+)\)")
#     with open(sql_path, encoding="utf-8") as f:
#         for line in f:
#             if line.startswith("INSERT INTO"):
#                 matches = pattern.findall(line)
#                 for m in matches:
#                     ct_id, rev_id, tag_id = m
#                     rows.append({
#                         "ct_id": int(ct_id),
#                         "ct_rev_id": int(rev_id),
#                         "ctd_id": int(tag_id)
#                     })
#     return pd.DataFrame(rows)