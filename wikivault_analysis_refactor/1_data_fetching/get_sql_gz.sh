set -u

# Usage: ./get_sql_gz.sh YYYYMMDD [page change_tag change_tag_def user user_groups]
# Example: ./get_sql_gz.sh 20260201 page change_tag change_tag_def user user_groups

if [ -z "${1:-}" ]; then
    echo "Error: Date parameter required"
    echo "Usage: $0 YYYYMMDD [page change_tag change_tag_def user user_groups]"
    exit 1
fi

DATE="$1"
shift || true

BASE_URL="https://dumps.wikimedia.org/kowiki/${DATE}"
TARGET_DIR="/n/fs/hamcore/inhwa/ko-wiki/wikivault_analysis_refactor/data/raw/${DATE}"

mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR"

if [ "$#" -eq 0 ]; then
    FILE_KEYS=(page change_tag change_tag_def user user_groups)
else
    FILE_KEYS=("$@")
fi

for KEY in "${FILE_KEYS[@]}"; do
    FILE_NAME="kowiki-${DATE}-${KEY}.sql.gz"
    SQL_NAME="kowiki-${DATE}-${KEY}.sql"

    if [ -f "$FILE_NAME" ]; then
        echo "Already downloaded: $FILE_NAME"
    else
        echo "Downloading: $FILE_NAME"
        wget -c "$BASE_URL/$FILE_NAME" -O "$FILE_NAME"
    fi

    if [ -f "$SQL_NAME" ]; then
        echo "Already unzipped: $SQL_NAME"
    else
        gunzip -c "$FILE_NAME" > "$SQL_NAME"
        if [ $? -eq 0 ]; then
            echo "Completed: $SQL_NAME"
        else
            echo "Failed: $SQL_NAME"
        fi
    fi
done
