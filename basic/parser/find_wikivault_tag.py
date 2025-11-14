import pandas as pd
import re

def load_change_tag(sql_path):

    rows = []
    pattern = re.compile(r"\((\d+),(\d+),[^)]*?(\d+)\)")
    with open(sql_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("INSERT INTO"):
                matches = pattern.findall(line)
                for m in matches:
                    ct_id, rev_id, tag_id = m
                    if (int(tag_id) == 164):
                        print(int(rev_id))
                    rows.append({
                        "ct_id": int(ct_id),
                        "ct_rev_id": int(rev_id),
                        "ctd_id": int(tag_id)
                    })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    load_change_tag(
        sql_path="../dumps/sql/change_tag.sql"
    )