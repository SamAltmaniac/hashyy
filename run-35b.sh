#!/usr/bin/env bash
# Headless Linux / NixOS launcher for Qwen3.6-35B-A3B (~15 GiB; fits 100% in 12 GB VRAM + 32 GB RAM)
#
# Crucial Ryzen 5 1500X (Zen 1) optimization:
#   Instead of computing offloaded -ncmoe layers on Zen 1's split 128-bit AVX2 units, we enable
#   GGML_CUDA_REGISTER_HOST=1 (page-locks the ~2-4 GiB of host experts via cudaHostRegisterReadOnly)
#   and upstream's --moe-cache-mib with --moe-cache-cpu-share 0.0 so 100% of MoE expert GEMMs
#   execute on the RTX 5070!
#
# Profiles:
#   PROFILE=FAST     (default) UD-IQ3_XXS, NCMOE=8,  MOE_CACHE_MIB=1280, speculation off
#   PROFILE=QUALITY            UD-Q4_K_M,  NCMOE=24, MOE_CACHE_MIB=1536, MTP draft n-max=3
set -euo pipefail

ROOT="${MOE_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PROFILE="${PROFILE:-FAST}"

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

KVCACHE="${MOE_KVCACHE:-$ROOT/kvcache}"
CTX="${CTX:-16384}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8080}"

SPEC_ARGS=()
if [ "${PROFILE^^}" = "FAST" ]; then
  MODEL="${MOE_MODEL_35B:-$ROOT/models/Qwen3.6-35B-A3B-UD-IQ3_XXS.gguf}"
  NCMOE="${NCMOE:-8}"
  MOE_CACHE_MIB="${MOE_CACHE_MIB:-1280}"
else
  MODEL="${MOE_MODEL_35B:-$ROOT/models/Qwen3.6-35B-A3B-UD-Q4_K_M.gguf}"
  NCMOE="${NCMOE:-24}"
  MOE_CACHE_MIB="${MOE_CACHE_MIB:-1536}"
  SPEC_ARGS=(--spec-type draft-mtp --spec-draft-n-max 3)
fi

if [ ! -f "$MODEL" ]; then
  echo "error: model not found at $MODEL (download with ./scripts/dl_35b.sh or set \$MOE_MODEL_35B)" >&2
  exit 1
fi

mkdir -p "$KVCACHE"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export GGML_CUDA_REGISTER_HOST=1

TASKSET_PREFIX=()
if [ "${PIN_CCX:-1}" != "0" ] && command -v taskset >/dev/null 2>&1 && [ -r /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list ]; then
  CCX0="$(cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list)"
  if [ -n "$CCX0" ]; then
    TASKSET_PREFIX=(taskset -c "$CCX0")
  fi
fi

exec "${TASKSET_PREFIX[@]}" "$SERVER" \
  -m "$MODEL" \
  -fit off \
  -ngl 99 -ncmoe "$NCMOE" \
  --moe-cache-mib "$MOE_CACHE_MIB" \
  --moe-cache-cpu-share 0.0 \
  -fa on -ctk q8_0 -ctv q8_0 -ub 256 -c "$CTX" -np 1 \
  "${SPEC_ARGS[@]}" \
  --slot-save-path "$KVCACHE" --jinja \
  --host "$HOST" --port "$PORT" \
  "$@"
