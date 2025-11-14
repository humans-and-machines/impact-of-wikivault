import pandas as pd

change_tag_def_path = "../dumps/sql/change_tag_def.sql"
change_tag_path = "../dumps/sql/change_tag.sql"
user_groups_path = "../dumps/sql/kowiki-20250901-user_groups.sql"

def load_change_tag_def(path):
    rows = []
    with open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                parts = line.split("VALUES", 1)[1].strip().rstrip(";")
                for tup in parts.split("),("):
                    tup = tup.strip("()")
                    values = tup.split(",")
                    rows.append(values)
    return pd.DataFrame(rows)

def load_change_tag(path):
    rows = []
    with open(path, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                parts = line.split("VALUES", 1)[1].strip().rstrip(";")
                for tup in parts.split("),("):
                    tup = tup.strip("()")
                    values = tup.split(",")
                    rows.append(values)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tag_def = load_change_tag_def(change_tag_def_path)
    change_tag = load_change_tag(change_tag_path)
    # user_groups = load_user_groups(user_groups_path)

    print("=== change_tag_def columns ===")
    print(tag_def.head())
    print("Columns:", tag_def.columns.tolist())

    print("\n=== change_tag columns ===")
    print(change_tag.head())
    print("Columns:", change_tag.columns.tolist())
    # print("\n=== user_groups columns ===")
    # print(user_groups.head())
    # print("Columns:", user_groups.columns.tolist())
    # groups = user_groups[1].str.strip("'")   # 따옴표 제거
    # print("총 그룹 종류 수:", groups.nunique())
    # print("그룹 이름 목록:", groups.unique())
