set -u   

BASE_URL="https://dumps.wikimedia.org/kowiki/20251101"
TARGET_DIR="/n/fs/hamcore/inhwa/ko-wiki/basic/dumps/20251101"
FILE_NAME="kowiki-20251101-user_groups.sql.gz"
SQL_NAME="kowiki-20251101-user_groups.sql"

cd "$TARGET_DIR"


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
        echo "Failed"
    fi
fi
