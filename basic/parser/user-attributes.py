import pandas as pd

def load_user_groups(sql_path):
    # user_groups.sql 읽기
    rows = []
    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                # INSERT 라인에서 튜플만 추출
                tuples = line.split("VALUES")[1].strip().rstrip(";")
                entries = tuples.split("),(")
                for entry in entries:
                    entry = entry.strip("()")
                    parts = entry.split(",")
                    user_id = int(parts[0])
                    group = parts[1].strip().strip("'")
                    rows.append({"user_id": user_id, "group": group})
    return pd.DataFrame(rows)

def build_user_attributes(sql_path, output_csv):
    print("Loading user_groups.sql ...")
    df = load_user_groups(sql_path)

    # 관심 그룹만 필터링
    target_groups = ["sysop", "bot", "extendedconfirmed", "autopatrolled", "rollbacker"]
    df = df[df["group"].isin(target_groups)]

    # user_id별 wide-format pivot
    user_attrs = (
        df.assign(value=1)
          .pivot_table(index="user_id", columns="group", values="value", fill_value=0)
          .reset_index()
    )

    # 컬럼 이름 정리
    user_attrs = user_attrs.rename(columns={
        "sysop": "is_sysop",
        "bot": "is_bot",
        "extendedconfirmed": "is_extendedconfirmed",
        "autopatrolled": "is_autopatrolled",
        "rollbacker": "is_rollbacker"
    })

    print(f"Saving attributes to {output_csv} ...")
    user_attrs.to_csv(output_csv, index=False)
    print("Done! ✅")

if __name__ == "__main__":
    build_user_attributes(
        sql_path="../dumps/20251101/kowiki-20251101-user_groups.sql",
        output_csv="../dumps/user_attributes.csv"
    )
