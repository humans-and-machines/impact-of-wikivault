#!/bin/bash
set -euo pipefail

if [[ "$#" -lt 5 || "$#" -gt 6 || ( "$#" -eq 6 && "${6:-}" != "--clean" ) ]]; then
  echo "Usage: $0 YYYYMMDD TARGET_EN_IDS_PKL WORK_DIR PARTS_DIR FINAL_OUTPUT [--clean]"
  exit 1
fi

DATE="$1"
TARGET_EN_IDS_PKL="$2"
WORK_DIR="$3"
PARTS_DIR="$4"
FINAL_OUTPUT="$5"
CLEAN="${6:-}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

BASE_URL="https://dumps.wikimedia.org/enwiki/${DATE}"
LOG_DIR="${WORK_DIR}/logs"
LOG_FILE="${LOG_DIR}/download_process.log"
FILES_TXT="${WORK_DIR}/files.txt"

mkdir -p "$WORK_DIR" "$PARTS_DIR" "$LOG_DIR"

echo ">>> [1/4] Fetching enwiki stub-meta-history file list for ${DATE}"

wget -q -O - "${BASE_URL}/" | \
  awk -F '"' '/enwiki-'"${DATE}"'-stub-meta-history[0-9]+\.xml\.gz/ {print $2}' | \
  sed 's|^/enwiki/'"${DATE}"'/||' | \
  awk -v base="$BASE_URL" '{print base "/" $1}' > "$FILES_TXT"

TOTAL=$(wc -l < "$FILES_TXT" | tr -d ' ')
echo "Found ${TOTAL} history files"

if [ "$TOTAL" -eq 0 ]; then
  echo "No enwiki stub-meta-history files found for ${DATE}"
  exit 1
fi

echo ">>> [2/4] Downloading and processing history files"

i=0
while read -r URL; do

  i=$((i+1))
  FILE=$(basename "$URL")
  LOCAL_GZ="${WORK_DIR}/${FILE}"
  PART_NAME="${FILE%.xml.gz}.parquet"
  PART_PATH="${PARTS_DIR}/${PART_NAME}"

  echo
  echo "============================================================"
  echo "[$i/$TOTAL] ${FILE}"
  echo "============================================================"

  if [ -f "$PART_PATH" ]; then
    echo "Part already exists, skipping: $PART_PATH"
    continue
  fi

  echo "Downloading: $URL"
  wget -c -nv "$URL" -O "$LOCAL_GZ" >> "$LOG_FILE" 2>&1

  echo "Processing: $LOCAL_GZ"

  python "$SCRIPT_DIR/extract_en_creation_from_history.py" \
    --history-gz "$LOCAL_GZ" \
    --target-en-ids-pkl "$TARGET_EN_IDS_PKL" \
    --output "$PART_PATH" \
    --verbose-every 100000

  echo "Finished processing: $PART_PATH"

  if [[ "$CLEAN" == "--clean" ]]; then
    echo "Deleting downloaded dump: $LOCAL_GZ"
    rm -f "$LOCAL_GZ"
  fi

done < "$FILES_TXT"

echo
echo ">>> [3/4] Combining part parquet files"

python "$SCRIPT_DIR/combine_en_creation_parts.py" \
  --parts-dir "$PARTS_DIR" \
  --final-output "$FINAL_OUTPUT"

echo
echo ">>> [4/4] Done"
echo "Final lookup saved to: $FINAL_OUTPUT"
echo "Part files remain in: $PARTS_DIR"
