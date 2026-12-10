#!/bin/bash

# Usage: ./get_logging_xml.sh YYYYMMDD

if [ -z "$1" ]; then
  echo "Usage: $0 YYYYMMDD"
  exit 1
fi

DATE="$1"
BASE_URL="https://dumps.wikimedia.org/kowiki/${DATE}"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
DATA_DIR="${WIKIVAULT_DATA_DIR:-$SCRIPT_DIR/../data}"
TARGET_DIR="$DATA_DIR/raw/${DATE}/logging"
LOG_FILE="$TARGET_DIR/download_logging.log"

mkdir -p "$TARGET_DIR"
cd "$TARGET_DIR" || exit 1

echo ">>> Downloading kowiki logging dump for date: ${DATE}"

echo ">>> Trying recombined logging dump..."

wget -q -O - "$BASE_URL/" | \
  awk -F '"' '/pages-logging\.xml\.gz/ {print $2}' > files.txt

TOTAL=$(wc -l < files.txt)
echo "Total $TOTAL recombined logging files found."

# fallback to split files
if [ "$TOTAL" -eq 0 ]; then
  echo ">>> No recombined file. Trying split logging files..."

  wget -q -O - "$BASE_URL/" | \
    awk -F '"' '/pages-logging[0-9]+\.xml\.gz/ {print $2}' > files.txt

  TOTAL=$(wc -l < files.txt)
  echo "Total $TOTAL split logging files found."
fi

if [ "$TOTAL" -eq 0 ]; then
  echo "No logging dump files found."
  exit 1
fi

echo ">>> Downloading files..."

while read -r FILE; do
  case "$FILE" in
    https://*) URL="$FILE" ;;
    /*) URL="https://dumps.wikimedia.org$FILE" ;;
    *) URL="$BASE_URL/$FILE" ;;
  esac
  echo "Downloading: $URL"
  wget -c -nv "$URL" -O "$(basename "$FILE")" >> "$LOG_FILE" 2>&1
done < files.txt

echo ">>> Done downloading logging dumps."