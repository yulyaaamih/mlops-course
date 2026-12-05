#!/usr/bin/env bash
set -euo pipefail

URL="${URL:-http://localhost:8000}"
DURATION="${1:-180}"
PAUSE="${2:-60}"

run_phase() {
  local name="$1" path="$2" body="$3"
  local count=0
  local end=$((SECONDS + DURATION))
  echo "$name: старт, $DURATION с"
  while [ "$SECONDS" -lt "$end" ]; do
    curl -sf -o /dev/null -X POST "$URL$path" -H 'Content-Type: application/json' -d "@$body"
    count=$((count + 1))
  done
  echo "$name: $count запросов за $DURATION с"
}

run_phase "одиночные" /predict examples/request.json
echo "пауза $PAUSE с"
sleep "$PAUSE"
run_phase "батчи по 100" /predict/batch examples/batch_100.json
