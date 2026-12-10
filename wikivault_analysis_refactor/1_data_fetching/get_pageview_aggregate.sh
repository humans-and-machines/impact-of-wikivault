#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || exit 1
SCRIPT="$SCRIPT_DIR/get_pageview_data.py"
BASE_DIR="${WIKIVAULT_DATA_DIR:-$SCRIPT_DIR/../data}/1_raw/pageviews"
RUN_LOG_DIR="${BASE_DIR}/_run_logs"

START_YEAR=2024
START_MONTH=7
END_YEAR=2026
END_MONTH=2

# 동시에 몇 개 월까지 돌릴지
MAX_JOBS=3

mkdir -p "$RUN_LOG_DIR"

run_month() {
  local YEAR=$1
  local MONTH_NUM=$2
  local MONTH
  MONTH=$(printf "%02d" "$MONTH_NUM")

  local MONTH_TAG="${YEAR}${MONTH}"
  local START_DATE="${YEAR}-${MONTH}-01"

  local END_DATE
  END_DATE=$(python - <<PY
import calendar
year = $YEAR
month = $MONTH_NUM
last_day = calendar.monthrange(year, month)[1]
print(f"{year:04d}-{month:02d}-{last_day:02d}")
PY
)

  local OUTPUT_DIR="${BASE_DIR}/${MONTH_TAG}"
  local CACHE_DIR="${OUTPUT_DIR}/cache"
  local LOG_FILE="${RUN_LOG_DIR}/${MONTH_TAG}.log"
  local STATUS_FILE="${RUN_LOG_DIR}/${MONTH_TAG}.status"

  echo "======================================"
  echo "Processing ${MONTH_TAG}"
  echo "START_DATE=${START_DATE}"
  echo "END_DATE=${END_DATE}"
  echo "OUTPUT_DIR=${OUTPUT_DIR}"
  echo "CACHE_DIR=${CACHE_DIR}"
  echo "LOG_FILE=${LOG_FILE}"
  echo "======================================"

  mkdir -p "$OUTPUT_DIR" "$CACHE_DIR"

  if python "$SCRIPT" \
    --start-date "$START_DATE" \
    --end-date "$END_DATE" \
    --output-dir "$OUTPUT_DIR" \
    --cache-dir "$CACHE_DIR" \
    > "$LOG_FILE" 2>&1
  then
    echo "SUCCESS" > "$STATUS_FILE"
    echo "✅ SUCCESS ${MONTH_TAG}"
  else
    echo "FAILED" > "$STATUS_FILE"
    echo "❌ FAILED ${MONTH_TAG} (see ${LOG_FILE})"
  fi
}

export SCRIPT BASE_DIR RUN_LOG_DIR
export -f run_month

MONTH_LIST=()

for YEAR in $(seq "$START_YEAR" "$END_YEAR"); do
  for MONTH_NUM in $(seq 1 12); do

    if (( YEAR == START_YEAR && MONTH_NUM < START_MONTH )); then
      continue
    fi

    if (( YEAR == END_YEAR && MONTH_NUM > END_MONTH )); then
      continue
    fi

    MONTH=$(printf "%02d" "$MONTH_NUM")
    MONTH_TAG="${YEAR}${MONTH}"
    MONTH_LIST+=("${MONTH_TAG}")

    run_month "$YEAR" "$MONTH_NUM" &

    while (( $(jobs -r | wc -l) >= MAX_JOBS )); do
      sleep 2
    done

  done
done

wait

echo "======================================"
echo "Run complete"
echo "======================================"

FAILED_MONTHS=()
SUCCESS_MONTHS=()
MISSING_STATUS_MONTHS=()

for MONTH_TAG in "${MONTH_LIST[@]}"; do
  STATUS_FILE="${RUN_LOG_DIR}/${MONTH_TAG}.status"

  if [[ ! -f "$STATUS_FILE" ]]; then
    MISSING_STATUS_MONTHS+=("${MONTH_TAG}")
    continue
  fi

  STATUS=$(cat "$STATUS_FILE")
  if [[ "$STATUS" == "SUCCESS" ]]; then
    SUCCESS_MONTHS+=("${MONTH_TAG}")
  else
    FAILED_MONTHS+=("${MONTH_TAG}")
  fi
done

echo "Successful months: ${#SUCCESS_MONTHS[@]}"
if [ ${#SUCCESS_MONTHS[@]} -gt 0 ]; then
  for m in "${SUCCESS_MONTHS[@]}"; do
    echo "  ✅ $m"
  done
fi

echo
echo "Failed months: ${#FAILED_MONTHS[@]}"
if [ ${#FAILED_MONTHS[@]} -gt 0 ]; then
  for m in "${FAILED_MONTHS[@]}"; do
    echo "  ❌ $m  (log: ${RUN_LOG_DIR}/${m}.log)"
  done
fi

echo
echo "Missing status months: ${#MISSING_STATUS_MONTHS[@]}"
if [ ${#MISSING_STATUS_MONTHS[@]} -gt 0 ]; then
  for m in "${MISSING_STATUS_MONTHS[@]}"; do
    echo "  ⚠️ $m"
  done
fi