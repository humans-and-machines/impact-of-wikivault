# import mwxml, glob, os

# # history XML 파일 중 하나만 샘플링
# sample_file = sorted(
#     glob.glob("/n/fs/scratch/is7710/ko-wiki/dumps/xml/kowiki-20250901-pages-meta-history*.xml-*")
# )[0]

# with open(sample_file, "rb") as f:
#     dump = mwxml.Dump.from_file(f)
#     page = next(dump)          # 첫 번째 page
#     rev = next(iter(page))     # 그 page의 첫 번째 revision

#     print("=== dir(rev) ===")
#     print(dir(rev))            # 가능한 attribute / method 이름 전부

#     print("\n=== vars(rev) ===")
#     print(vars(rev))           # 실제 값이 들어있는 인스턴스 dict

#     if rev.user:
#         print("\n=== dir(rev.user) ===")
#         print(dir(rev.user))   # user 객체 속성
#         print("\n=== vars(rev.user) ===")
#         print(vars(rev.user))
#     else:
#         print("\n이 revision에는 로그인 사용자가 없습니다.")

import pandas as pd

# CSV 불러오기
df = pd.read_csv("../dumps/revisions_with_tags3.csv")

# wikivault가 있는 revision 개수 세기
# count = df["has_wikivault"].sum()

# print(f"wikivault가 있는 revision 수: {count}")
print("🔹 컬럼 목록:", list(df.columns))
print("🔹 head:", df[["rev_id", "ct_rev_id"]].head(10))
print(df["has_wikivault"].head(10))
print(df["has_wikivault"].dtype)
