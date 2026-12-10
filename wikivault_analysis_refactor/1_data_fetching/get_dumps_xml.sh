#!/bin/bash

# Usage: ./get_dumps_xml.sh YYYYMMDD DUMP_TYPE [--clean]
# Example: ./get_dumps_xml.sh 20260201 -pages-meta-history

if [ "$#" -lt 2 ]; then
  echo "Error: Date parameter required"
  echo "Usage: $0 YYYYMMDD DUMP_TYPE [--clean]"
  echo "Example: $0 20260201 -pages-meta-history"
  exit 1
fi

DATE="$1"
TYPE="$2"
DO_CLEAN=false
if [ "${3:-}" = "--clean" ]; then
  DO_CLEAN=true
fi
BASE_URL="https://dumps.wikimedia.org/kowiki/${DATE}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
DATA_DIR="${WIKIVAULT_DATA_DIR:-$SCRIPT_DIR/../data}"
TARGET_DIR="$DATA_DIR/raw/${DATE}"
OUT_DIR="$TARGET_DIR/extracted"
LOG_FILE="$TARGET_DIR/extract.log"

mkdir -p "$OUT_DIR"
cd "$TARGET_DIR"

echo ">>> Downloading kowiki dumps for date: ${DATE}"
echo ">>> [1/4] fetching file lists..."
wget -q -O - "$BASE_URL/" | \
  awk -F '"' '/kowiki-'"${DATE}""${TYPE}"'.*\.7z/ {print $2}' | \
  sed 's|^/kowiki/'"${DATE}"'/||' | \
  awk -v base="$BASE_URL" '{print base "/" $1}' > files.txt

TOTAL=$(wc -l < files.txt)
echo "Total $TOTAL dump files found."

if [ "$TOTAL" -eq 0 ]; then
  LOCAL_7Z=$(find . -maxdepth 1 -type f -name "*.7z" | wc -l | tr -d ' ')
  if [ "$LOCAL_7Z" -gt 0 ]; then
    echo "No URLs found; using local .7z files for extraction."
    find . -maxdepth 1 -type f -name "*.7z" -printf "%p\n" > files.txt
  else
    echo "No dump files listed and no local .7z files found."
    exit 1
  fi
fi

echo ">>> [2/4] Downloading file..."
while read -r FILE; do
  echo "Downloading: $FILE"
  wget -c -nv "$FILE" -O "$(basename "$FILE")" >> "$LOG_FILE" 2>&1
done < files.txt

echo "Downloaded all files"

if ! command -v 7za &> /dev/null; then
  echo "7za not installed."
  exit 1
fi

if [ ! -f files.txt ]; then
  echo "No files.txt found."
  exit 1
fi

mapfile -t URLS < files.txt
TOTAL="${#URLS[@]}"

extract_one() {
  local URL="$1"
  local FILE=$(basename "$URL")
  local OUT_XML="${FILE%.7z}.xml"

  if [ -s "$OUT_DIR/$OUT_XML" ]; then
    echo "unzipped: $OUT_XML"
    return 0
  fi

  if [ ! -f "$FILE" ]; then
    echo "Skip: $FILE"
    return 0
  fi

  if ! 7za x -y "$FILE" -o"$OUT_DIR" >> "$LOG_FILE" 2>&1; then
    echo "Extraction failed: $FILE" >&2
    return 1
  fi
  echo "Completed: $OUT_XML"

  if [ "$DO_CLEAN" = true ]; then
    rm -f "$FILE"
    echo "Deleted: $FILE"
  fi
}

i=0
for URL in "${URLS[@]}"; do
  ((i++))
  echo "[$i/$TOTAL]"
  extract_one "$URL" || exit 1
done

