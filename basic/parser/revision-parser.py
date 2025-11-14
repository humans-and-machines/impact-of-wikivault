import mwxml, csv, glob, argparse, os

def main(input_dir, output_path):
    files = sorted(glob.glob(os.path.join(
        input_dir, "kowiki-20250901-pages-meta-history*.xml-*"
    )))

    with open(output_path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow([
            "page_id",
            "page_title",
            "namespace",
            "rev_id",
            "parent_id",
            "timestamp",
            "minor",          # 소규모 편집 여부
            "user_id",
            "user_text",
            "comment",
            "bytes",          # 바이트 단위 크기
            "sha1",           # 해시
            "model",          # 컨텐츠 모델 (wikitext 등)
            "format",         # 컨텐츠 포맷
            "text_len"        # 본문 길이
        ])

        for path in files:
            print(f"Processing {path}")
            with open(path, "rb") as f:
                for page in mwxml.Dump.from_file(f):
                    for rev in page:
                        # 사용자 객체 안전하게 추출
                        user_id = getattr(rev.user, "id", None) if rev.user else None
                        user_text = getattr(rev.user, "text", None) if rev.user else None

                        writer.writerow([
                            page.id,
                            page.title,
                            page.namespace,
                            rev.id,
                            rev.parent_id,
                            rev.timestamp,
                            getattr(rev, "minor", False),
                            user_id,
                            user_text,
                            rev.comment,
                            rev.bytes,
                            rev.sha1,
                            rev.model,
                            rev.format,
                            len(rev.text or "")
                        ])

                        # 큰 파일 대비 주기적 flush
                        if out.tell() % (50 * 1024 * 1024) < 1000:
                            out.flush()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True, help="xml 덤프가 있는 폴더 경로")
    ap.add_argument("--output", required=True, help="저장할 CSV 경로")
    args = ap.parse_args()
    main(args.input_dir, args.output)

# import mwxml, csv, glob, argparse, os

# def main(input_dir, output_path):
#   files = sorted(glob.glob(os.path.join(input_dir, "kowiki-20250901-pages-meta-history*.xml-*")))
#   with open(output_path, "w", newline = "", encoding="utf-8") as out:
#     writer = csv.writer(out)
#     writer.writerow(["page_title", "rev_id", "timestamp", "user_text", "user_id", "comment", "text_len"])

#     for path in files:
#       print(f"Processing {path}")
#       with open(path, 'rb') as f:
#         for page in mwxml.Dump.from_file(f):
#           for rev in page:
#             writer.writerow([
#               page.title,
#               rev.id,
#               rev.timestamp,
#               getattr(rev, "user_text", None),
#               getattr(rev, "id", None),
#               rev.comment,
#               len(rev.text or "")
#             ])
#             if out.tell() % (50*1024*1024) < 1000:
#               out.flush()



# if __name__ == "__main__":
#   ap = argparse.ArgumentParser()
#   ap.add_argument("--input-dir", required=True)
#   ap.add_argument("--output", required=True)
#   args = ap.parse_args()
#   main(args.input_dir, args.output)
