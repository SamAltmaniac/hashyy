#!/usr/bin/env bash
# Headless Linux / NixOS launcher for the FULL UNPRUNED 177B Qwen3.8-Flash-Next (UD-IQ3_XXS, 76.3 GiB)
# Tuned for: Ryzen 5 1500X (znver1, 2xCCX) + Headless RTX 5070 12 GB (sm_120) + 32 GB RAM + SATA SSD
#
# Memory tiering on headless 12 GB VRAM + 32 GB RAM (~36 GiB / 80% of all 45.29 GiB experts resident):
#   Tier 1 (VRAM L1):   MOE_CACHE=7.2G (~79 slots/layer; 0 MB desktop VRAM overhead headless).
#                       Lower to 6G if another process shares the GPU.
#   Tier 2 (Hot file):  models/flashnext/experts.hot (~19 GiB sequential read-only mmap, 2 MiB THP,
#                       cudaHostRegisterReadOnly, 0-thread async stream DMA). Build/rebuild with:
#                         python3 bench/mkhot.py kvcache/expert.heat models/flashnext/experts.hot 19 79
#   Tier 3 (OS cache):  ~10 GiB disjoint Linux page cache (L1 warm & GPU weights dropped via
#                       POSIX_FADV_DONTNEED; cold misses LBA-sorted via io_uring for SATA AHCI NCQ).
set -euo pipefail

ROOT="${MOE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"

# Resolve llama-server binary: explicit $MOE_SERVER -> Nix flake ./result -> local CMake build -> PATH
if [ -n "${MOE_SERVER:-}" ]; then
  SERVER="$MOE_SERVER"
elif [ -x "$ROOT/result/bin/llama-server" ]; then
  SERVER="$ROOT/result/bin/llama-server"
elif [ -x "$ROOT/src/lcpp/build-ms/bin/llama-server" ]; then
  SERVER="$ROOT/src/lcpp/build-ms/bin/llama-server"
elif command -v llama-server >/dev/null 2>&1; then
  SERVER="$(command -v llama-server)"
else
  echo "error: llama-server not found (run 'nix build' or './build-moestream.sh', or set \$MOE_SERVER)" >&2
  exit 1
fi

MODEL="${MOE_MODEL:-$ROOT/models/flashnext/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf}"
HOT="${MOE_HOT:-$ROOT/models/flashnext/experts.hot}"
KVCACHE="${MOE_KVCACHE:-$ROOT/kvcache}"
MOE_CACHE="${MOE_CACHE:-7.2G}"
IO_THREADS="${IO_THREADS:-4}"
CTX="${CTX:-32768}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

if [ ! -f "$MODEL" ]; then
  echo "error: model not found at $MODEL (download with ./scripts/dl_full.sh or set \$MOE_MODEL)" >&2
  exit 1
fi

mkdir -p "$KVCACHE"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export LLAMA_MOE_STREAM_KEEP_MMAP=1
export LLAMA_MOE_STREAM_HEAT="${LLAMA_MOE_STREAM_HEAT:-$KVCACHE/expert.heat}"

if [ -f "$HOT" ] && [ -f "${HOT}.idx" ]; then
  export LLAMA_MOE_STREAM_HOT="$HOT"
else
  echo "note: no hot file at $HOT (running on VRAM L1 + OS page cache + io_uring)." >&2
  echo "      Once $LLAMA_MOE_STREAM_HEAT accumulates usage, build a 19 GiB hot file for 1-pass DMA:" >&2
  echo "        python3 bench/mkhot.py \"$LLAMA_MOE_STREAM_HEAT\" \"$HOT\" 19 79" >&2
fi

# Pin to CCX0 L3 cache domain on multi-CCX Zen 1 (Ryzen 1500X) unless PIN_CCX=0
TASKSET_PREFIX=()
if [ "${PIN_CCX:-1}" != "0" ] && command -v taskset >/dev/null 2>&1 && [ -r /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list ]; then
  CCX0="$(cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list)"
  if [ -n "$CCX0" ]; then
    echo "pinning llama-server to CCX0 L3 CPUs: $CCX0"
    TASKSET_PREFIX=(taskset -c "$CCX0")
  fi
fi

exec "${TASKSET_PREFIX[@]}" "$SERVER" \
  -m "$MODEL" \
  --moe-stream \
  --moe-stream-cache "$MOE_CACHE" \
  --moe-stream-io-threads "$IO_THREADS" \
  --poll 0 -fit off \
  -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -ub 256 -c "$CTX" -np 1 \
  --slot-save-path "$KVCACHE" --jinja \
  --host "$HOST" --port "$PORT" \
  "$@"
