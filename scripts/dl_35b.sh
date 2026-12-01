#!/usr/bin/env bash
# Download Qwen3.6-35B-A3B GGUF weights (UD-IQ3_XXS for FAST profile, optional UD-Q4_K_M for QUALITY)
set -euo pipefail

ROOT="${MOE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
D="$ROOT/models"
mkdir -p "$D"
cd "$D"

BASE="https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/resolve/main"
FILES=("Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf")
if [ "${1:-}" = "--all" ] || [ "${PROFILE:-}" = "QUALITY" ]; then
  FILES+=("Qwen3.6-35B-A3B-UD-Q4_K_M.gguf")
fi

for f in "${FILES[@]}"; do
  echo "[$(date +%H:%M:%S)] downloading $f"
  curl -L -C - --retry 10 --retry-delay 5 --retry-all-errors -o "$f" "$BASE/$f" < /dev/null
  echo "[$(date +%H:%M:%S)] done $f -> $(stat -c%s "$f" 2>/dev/null) bytes"
done

ls -lh "${FILES[@]}"
df -h "$D" | tail -1
