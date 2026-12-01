#!/usr/bin/env bash
set -euo pipefail
ROOT="${MOE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
EXE="${MOE_SERVER:-$ROOT/src/lcpp/build-ms/bin/llama-server}"
LOG="$ROOT/bench/build.log"

while [ ! -x "$EXE" ]; do
    if grep -qE "BUILD FAILED|ninja: build stopped" "$LOG" 2>/dev/null; then
        echo "BUILD FAILED"
        grep -E "error:|BUILD FAILED|ninja: build stopped" "$LOG" | head -10
        exit 1
    fi
    sleep 15
done

echo "=== linked ==="
ls -la "$EXE"

cd "$ROOT/bench"
python3 qual.py
