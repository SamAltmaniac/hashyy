#!/usr/bin/env bash
# Build modified llama.cpp (upstream master + Linux io_uring & zero-copy hot-DMA MoE streaming)
#
# Usage:
#   ./build-moestream.sh                # full clone/patch (if needed) + configure + build
#   ./build-moestream.sh --incremental  # fast incremental rebuild of llama-server
#
# Tunables:
#   CPU_ARCH=znver1     target CPU microarchitecture (znver1 for Ryzen 1500X, znver3 for 5600GT, native)
#   CUDA_ARCH=120       CUDA SM architecture (120 for RTX 5070 Blackwell)
#   GGML_CUDA=ON        set OFF for a CPU-only verification build
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LCPP="$ROOT/src/lcpp"
PATCH="$ROOT/patches/0001-moe-stream-linux-nixos.patch"
BASE_COMMIT="2efe7f1d41f5c7403387e4e8fe1fa02a81e126ba"

CPU_ARCH="${CPU_ARCH:-znver1}"
CUDA_ARCH="${CUDA_ARCH:-120}"
USE_CUDA="${GGML_CUDA:-ON}"
JOBS="${JOBS:-$(nproc)}"

if [ "${1:-}" = "--incremental" ]; then
  exec cmake --build "$LCPP/build-ms" --target llama-server -j "$JOBS"
fi

if [ ! -d "$LCPP/.git" ]; then
  echo "=== cloning ggml-org/llama.cpp at $BASE_COMMIT ==="
  mkdir -p "$ROOT/src"
  git clone --filter=blob:none https://github.com/ggml-org/llama.cpp.git "$LCPP"
  git -C "$LCPP" checkout "$BASE_COMMIT"
  echo "=== applying $PATCH ==="
  git -C "$LCPP" apply "$PATCH"
fi

CFLAGS="-O3 -march=${CPU_ARCH} -mtune=${CPU_ARCH} -fno-plt"

CMAKE_ARGS=(
  -B "$LCPP/build-ms"
  -S "$LCPP"
  -G Ninja
  -DCMAKE_BUILD_TYPE=Release
  -DGGML_NATIVE=OFF
  -DCMAKE_C_FLAGS="$CFLAGS"
  -DCMAKE_CXX_FLAGS="$CFLAGS"
  -DGGML_LTO=ON
  -DLLAMA_CURL=OFF
  -DLLAMA_BUILD_TESTS=OFF
  -DLLAMA_BUILD_EXAMPLES=OFF
)

if [ "$USE_CUDA" = "ON" ]; then
  CMAKE_ARGS+=(
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
    -DGGML_CUDA_FA_ALL_QUANTS=ON
  )
fi

echo "=== configuring (CPU_ARCH=$CPU_ARCH, GGML_CUDA=$USE_CUDA, CUDA_ARCH=$CUDA_ARCH) ==="
cmake "${CMAKE_ARGS[@]}"

echo "=== building llama-server & llama-bench (-j $JOBS) ==="
cmake --build "$LCPP/build-ms" --target llama-server llama-bench -j "$JOBS"

echo "=== DONE ==="
ls -lh "$LCPP/build-ms/bin/llama-server" "$LCPP/build-ms/bin/llama-bench"
