# Running a 177B model on a 12 GB card (Linux / NixOS)

A **full, unpruned 177B mixture-of-experts model** — 76.3 GiB of weights (`Qwen3.8-Flash-Next`,
`UD-IQ3_XXS`) — plus a fast **35B MoE model** (`Qwen3.6-35B-A3B`) running on a **headless Linux /
NixOS** box with a single **RTX 5070 (12 GB)**, **32 GB DDR4 RAM**, **AMD Ryzen 5 1500X** (`znver1`,
2×CCX), and a **SATA SSD**.

Originally developed and benchmarked at **11.5 tok/s** (177B) and **62.6 tok/s** (35B) on Windows
(see `RESULTS.md` and `bench/FINDINGS.md`), this repository is now **pure Linux / NixOS** and
rebased onto current upstream `ggml-org/llama.cpp` (`2efe7f1d4`) with an aggressive Linux-native
MoE streaming engine (`io_uring` + `IORING_OP_READ_FIXED` + LBA-sorted SATA NCQ batching +
0-thread read-only 2 MiB THP hot-expert DMA + strictly disjoint 3-tier memory accounting).

---

## Table of contents

1. [Quick start (NixOS & Linux)](#1-quick-start-nixos--linux)
2. [NixOS system module (`services.hashyy`)](#2-nixos-system-module-serviceshashyy)
3. [What you get & memory tiering](#3-what-you-get--memory-tiering)
4. [How the Linux / NixOS engine works](#4-how-the-linux--nixos-engine-works)
5. [Using the server (LAN / Tailscale / OpenAI API)](#5-using-the-server-lan--tailscale--openai-api)
6. [Maintenance: building & updating `experts.hot`](#6-maintenance-building--updating-expertshot)
7. [Measuring & verifying on Linux](#7-measuring--verifying-on-linux)
8. [Environment variable reference](#8-environment-variable-reference)
9. [If you cloned this / Building from source](#9-if-you-cloned-this--building-from-source)
10. [Troubleshooting](#10-troubleshooting)
11. [What did not work (historical record)](#11-what-did-not-work-historical-record)
12. [Target hardware & BIOS notes](#12-target-hardware--bios-notes)

---

## 1. Quick start (NixOS & Linux)

### Build with Nix Flakes (recommended on NixOS)

```bash
# Build ./result/bin/llama-server (CUDA sm_120, -march=znver1, liburing, LTO, embedded WebUI)
nix build

# Verify host kernel / THP / memlock / SATA NCQ / PCIe link settings
./diag.sh
```

Or build imperatively on any Linux distro (`liburing-dev`, `cmake`, `ninja`, CUDA 12.8+):

```bash
./build-moestream.sh
```

### Download weights

```bash
# Full unpruned 177B Qwen3.8-Flash-Next (UD-IQ3_XXS, 3 shards, 76.3 GiB)
./scripts/dl_full.sh

# Fast 35B Qwen3.6-35B-A3B (UD-IQ3_XXS, ~15 GiB; pass --all to also grab UD-Q4_K_M)
./scripts/dl_35b.sh
```

### Launch (headless `0.0.0.0:8080`)

**177B (unpruned `Qwen3.8-Flash-Next`, 32k context):**

```bash
./run-full177b.sh
```

**35B (`Qwen3.6-35B-A3B`, `FAST` or `QUALITY`):**

```bash
./run-35b.sh                     # default PROFILE=FAST (UD-IQ3_XXS)
PROFILE=QUALITY ./run-35b.sh     # UD-Q4_K_M + --spec-type draft-mtp
```

Both launchers bind `0.0.0.0:8080` by default (override with `HOST=127.0.0.1 PORT=8080`) and
automatically pin `llama-server` to **CCX0's shared L3 CPUs** on multi-CCX Zen CPUs.

---

## 2. NixOS system module (`services.hashyy`)

Import `hashyy.nixosModules.default` in your system `flake.nix` to declaratively configure all
host-level kernel, VM, Transparent Huge Page, PAM `memlock`, SATA AHCI NCQ, Zen 1 C-state, and
headless NVIDIA Blackwell settings:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    hashyy.url = "github:SamAltmaniac/hashyy";
    hashyy.inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs = { self, nixpkgs, hashyy, ... }: {
    nixosConfigurations.inference = nixpkgs.lib.nixosSystem {
      system = "x86_64-linux";
      modules = [
        hashyy.nixosModules.default
        {
          services.hashyy = {
            enable = true;
            tuneSystem = true;       # iommu=pt, pcie_aspm=off, processor.max_cstate=1, THP=madvise,
                                     # unlimited memlock, zramSwap=false, SATA mq-deadline + read_ahead_kb=16
            enableService = false;   # set true to run llama-server as a systemd unit on boot
            openFirewall = true;     # open TCP 8080 on LAN / Tailscale
            profile = "177b";        # "177b" or "35b"
          };
        }
      ];
    };
  };
}
```

What `services.hashyy.tuneSystem = true` configures and why each setting matters on this hardware:

| Setting | Value | Why it moves tok/s on Ryzen 1500X + RTX 5070 + SATA SSD |
|---|---|---|
| Headless NVIDIA | `hardware.nvidia.open = true`, `nvidiaPersistenced = true` | Zero Xorg/Wayland VRAM tax (~0 MiB idle VRAM vs ~800 MiB under Windows WDDM) -> frees **+1.1 GiB more VRAM** for L1 expert slots (`7.2G`, ~79 slots/layer) |
| IOMMU passthrough | `iommu=pt` | Eliminates 1st-gen Zen AMD-Vi IOTLB translation overhead across 19 GiB of pinned DMA + SATA/NVMe scatter-gather |
| Zen 1 C-states & PCIe | `processor.max_cstate=1`, `pcie_aspm=off`, governor `performance` | Prevents Zen 1 C6 exit latency (~70–100 µs × 48 layers = 3–5 ms/tok) and PCIe L0s/L1 link wake stalls |
| Hugepages | `transparent_hugepage/enabled = madvise` | Backs `experts.hot` (`MADV_HUGEPAGE`) with **2 MiB hugepages** (9,728 2M PTEs instead of 4.98M 4K PTEs), slashing GPU/CPU TLB misses without system-wide THP compaction stalls |
| Locked memory | PAM `memlock = unlimited` + systemd `LimitMEMLOCK=infinity` | Allows unprivileged `cudaHostRegisterReadOnly` on 19 GiB `experts.hot` + `io_uring_register_buffers` on the 115 MiB staging ring |
| Swap / zram | `zramSwap.enable = false`, `vm.swappiness = 1`, `vm.vfs_cache_pressure = 50` | `IQ3_XXS` expert slabs are at Shannon entropy (zlib ratio 1.052 — incompressible); disabling zram saves Zen 1 CPU and keeps all 32 GB RAM available for hot + page cache |
| SATA AHCI queue | `scheduler = mq-deadline`, `read_ahead_kb = 16`, `nr_requests = 64` | `mq-deadline` LBA-sorts requests for AHCI NCQ (depth 32), while `read_ahead_kb=16` prevents wasting a 530 MB/s SATA link on cold neighbor slabs |

---

## 3. What you get & memory tiering

| Profile | Launcher | Model | VRAM Budget | Context | Architecture Path |
|---|---|---|---|---|---|
| **177B** | `./run-full177b.sh` | `Qwen3.8-Flash-Next` 177B (`UD-IQ3_XXS`, **unpruned**) | ~11.4 GB (`MOE_CACHE=7.2G`) | **32768** | `--moe-stream` (3-tier VRAM + `experts.hot` + `io_uring`) |
| **35B FAST** | `./run-35b.sh` | `Qwen3.6-35B-A3B` (`UD-IQ3_XXS`) | ~11.2 GB (`NCMOE=8`, `1280M` cache) | **16384** | `-ncmoe 8 --moe-cache-mib 1280 --moe-cache-cpu-share 0.0` |
| **35B QUALITY** | `PROFILE=QUALITY ./run-35b.sh` | `Qwen3.6-35B-A3B` (`UD-Q4_K_M` + MTP) | ~11.3 GB (`NCMOE=24`, `1536M` cache) | **16384** | `-ncmoe 24 --moe-cache-mib 1536 --spec-type draft-mtp` |

### Why 35B is drastically faster on Ryzen 1500X with `--moe-cache-mib`

Ryzen 5 1500X (`znver1`) executes 256-bit AVX2 by splitting ops across two 128-bit pipes and splits
its 8 MB L3 into two 4 MB CCX islands over 1st-gen Infinity Fabric. Plain `-ncmoe` runs offloaded
expert GEMMs on the CPU. Instead, [`run-35b.sh`](run-35b.sh) combines:
- `GGML_CUDA_REGISTER_HOST=1` — page-locks the ~2–4 GiB of host-resident MoE layers via `cudaHostRegisterReadOnly` (supported natively on Linux; unsupported on Windows WDDM!),
- `--moe-cache-mib 1280` — caches hot offloaded experts in spare RTX 5070 VRAM, and
- `--moe-cache-cpu-share 0.0` — DMA-streams any cache miss over PCIe Gen3 x16 onto the RTX 5070 so **0% of MoE expert GEMMs run on the Zen 1 CPU**.

### Strictly disjoint 3-tier memory budget for the 177B on SATA SSD

On a SATA SSD (~500 MB/s vs 2.85 GB/s NVMe), every physical SSD miss costs 5–6× more latency.
Eliminating **duplicate copies across VRAM, `experts.hot`, and the Linux page cache** is critical:

```
Total 177B routed experts: 48 layers × 512 experts × 1.886 MiB = 45.29 GiB

  Tier 1 — RTX 5070 VRAM L1 (--moe-stream-cache 7.2G):
    ~79 slots/layer = 7.20 GiB in VRAM (4.21 GiB non-expert GPU weights + KV fit in remaining 4.8 GiB).
    Post-load + post-warm POSIX_FADV_DONTNEED evicts both the 4.21 GiB of GPU-uploaded non-expert
    weights AND the 7.20 GiB of L1-warmed experts from host RAM -> 0 B duplicated in host RAM!

  Tier 2 — Page-locked read-only experts.hot (19.0 GiB):
    Skips top 79/layer (Tier 1). Opened O_RDONLY, mapped PROT_READ | MAP_SHARED, backed by 2 MiB
    hugepages (MADV_HUGEPAGE), locked via cudaHostRegisterReadOnly.
    Zero worker-thread dispatch, zero staging memcpy, 1-pass async PCIe DMA!

  Tier 3 — Linux Page Cache (~10.5 GiB remaining of 32 GB headless RAM):
    Holds cold-tail experts (ranks > ~10,800) + lazy PLE rows.
    True cold misses are batched across all 3 weights × K missed experts, sorted by (file_idx, LBA)
    for SATA AHCI NCQ, and submitted in one io_uring_submit_and_wait() using pre-registered pinned
    buffers (IORING_OP_READ_FIXED).

  ==> ~36.7 GiB / 45.29 GiB (~81% of all 24,576 experts) resident across VRAM + RAM!
```

---

## 4. How the Linux / NixOS engine works

All C++ / CUDA changes live in a single clean patch ([`patches/0001-moe-stream-linux-nixos.patch`](patches/0001-moe-stream-linux-nixos.patch)) against upstream `ggml-org/llama.cpp` commit `2efe7f1d41f5c7403387e4e8fe1fa02a81e126ba`:

1. **Zero-thread, zero-sync hot-expert DMA (`src/llama-moe-stream.cpp`, `ggml-cuda.cu`):**
   - `experts.hot` is opened `O_RDONLY`, mapped `PROT_READ | MAP_SHARED`, advised with `MADV_HUGEPAGE`, and registered via `ggml_backend_cuda_host_lock` (`cudaHostRegisterPortable | cudaHostRegisterReadOnly`).
   - At layer registration, every `(weight, expert)` pair is pre-resolved into a flat `O(1)` lookup table (`sl->hot_ptrs[wi * n_expert + e]`) — eliminating hash-table lookups during decode.
   - When a missed expert hits in `experts.hot`, the main graph thread enqueues `ggml_backend_tensor_set_async(wt.backend, ...)` **directly onto the CUDA backend's own compute stream** with zero worker-thread wakeups, zero mutexes, and zero `cudaStreamSynchronize` barriers (CUDA stream ordering guarantees the DMA completes before the layer's `mul_mat_id` kernel launches!).
2. **`io_uring` LBA-sorted fixed-buffer ring for cold misses:**
   - Allocates a 128-slab (4 KiB-aligned, ~115 MiB) pinned host arena registered simultaneously with **both** CUDA (`ggml_backend_dev_host_buffer_type`) and the Linux kernel (`io_uring_register_buffers`).
   - For all misses not in `experts.hot` (up to `10 × 3 = 30` slabs/layer), sorts the batch by `(file_idx, file_offset)` so SATA AHCI NCQ / NVMe sweeps monotonically in LBA order, submits every `IORING_OP_READ_FIXED` SQE in a **single syscall** (`io_uring_submit_and_wait`), and pipelines `ggml_backend_tensor_set_async` as CQEs complete.
3. **L1-cache-friendly metadata & non-blocking heat checkpoints:**
   - Replaced `std::unordered_map<int32_t, int32_t> expert_slot` (heap node allocations causing pointer-chasing misses across Zen 1 CCXs) with a flat 2 KiB `std::vector<int32_t>` indexed directly by expert ID (`0..511`), plus flat array `decay_hotness()`.
   - `save_heat()` snapshots counts in microseconds and writes `expert.heat.tmp` + atomic POSIX `std::rename` on a detached background saver thread so periodic 256-token checkpoints never stall decode on SATA writes.
4. **Disjoint page-cache reclamation (`llama-model.cpp`, `llama-model-loader.cpp`):**
   - Immediately after initial GPU weight upload, `reclaim_loaded_range` calls `POSIX_FADV_DONTNEED` on non-streamed GPU tensors, freeing **~4.21 GiB** of host RAM before streaming begins.
   - Startup L1 slot warm reads slabs in LBA order and drops those exact ranges from the OS page cache once uploaded to VRAM.
5. **PM QoS DMA latency guard:**
   - Opens `/dev/cpu_dma_latency` and holds a `5 µs` latency target for the lifetime of `llama_moe_stream`, preventing Zen 1 cores from entering deep C6 sleep between consecutive layer remaps.

---

## 5. Using the server (LAN / Tailscale / OpenAI API)

By default, `./run-full177b.sh`, `./run-35b.sh`, and `services.hashyy` listen on `0.0.0.0:8080`
and serve both the embedded **Chat WebUI** (`http://<host>:8080`) and the OpenAI-compatible API:

| Setting | Value |
|---|---|
| Base URL | `http://<nixos-host>:8080/v1` |
| API key | anything, e.g. `local` |
| Model name | anything |

Tool / function calling (`tools` / `tool_calls` via `--jinja`) and KV slot persistence
(`--slot-save-path kvcache`) work out of the box. To suppress `<think>...</think>` blocks on
reasoning prompts, pass `{"chat_template_kwargs": {"enable_thinking": false}}`.

---

## 6. Maintenance: building & updating `experts.hot`

As you use the 177B server, `kvcache/expert.heat` records undecayed routing counts across all
24,576 experts. Once it has accumulated usage (or starting immediately from `bench/expert_train.heat`),
build a **19 GiB** hot-expert file skipping the top **79** experts/layer held in the `7.2G` VRAM L1 cache:

```bash
# Stop llama-server first, then build a 19 GiB sequential hot file (skip=79 matches MOE_CACHE=7.2G):
python3 bench/mkhot.py kvcache/expert.heat models/flashnext/experts.hot 19 79
```

To bootstrap a hot file immediately on a brand-new clone before accumulating personal usage:

```bash
python3 bench/mkhot.py bench/expert_train.heat models/flashnext/experts.hot 19 79
```

> **Benchmarking hygiene:** Never benchmark on prompts that contributed to the heat file used by
> `mkhot.py`. `bench/heatgen.py` writes `bench/expert_train.heat` from a disjoint 24-prompt training
> set, and `bench/sweep.py` refuses any config that sets `LLAMA_MOE_STREAM_HEAT`.

---

## 7. Measuring & verifying on Linux

| Tool | Purpose |
|---|---|
| `./diag.sh` | Verifies CPU governor, CCX0 L3 CPUs, `iommu=pt`, `/dev/cpu_dma_latency`, `ulimit -l`, THP `[madvise]`, zram status, SATA/NVMe `read_ahead_kb` & NCQ depth, and NVIDIA PCIe link width/gen |
| `python3 bench/qual.py` | **Quality gate.** 6 factual checks + prose check against greedy output |
| `python3 bench/sweep.py --cold --cfg ...` | Config sweep with `/proc/diskstats` SSD MiB/tok + `/proc/meminfo` & `/proc/<pid>/status` tracking |
| `python3 bench/dropcache.py` | Unprivileged `POSIX_FADV_DONTNEED` eviction of GGUF shards from the Linux page cache |
| `python3 bench/diskprobe.py` | Live physical block-device MiB/tok & IOPS/tok sampler via `/proc/diskstats` |
| `python3 bench/qd.py --path <file>` | Multi-threaded Linux `pread(2)` (`O_DIRECT` + buffered) queue-depth benchmark |
| `scratchpad/pinmap.cu` | Standalone CUDA test for read-only `O_RDONLY` + `MADV_HUGEPAGE` + `cudaHostRegisterReadOnly` DMA |
| `scratchpad/h2d.cu` | Multi-threaded PCIe H2D ceiling benchmark |

---

## 8. Environment variable reference

### Launcher variables (`run-full177b.sh` / `run-35b.sh`)

| Variable | Default | Meaning |
|---|---|---|
| `MOE_CACHE` | `7.2G` | 177B VRAM L1 expert cache (`<G>`, `<M>`, or `<Ns>` slots, e.g. `7.2G`, `7200M`, `79s`) |
| `MOE_MODEL` | `models/flashnext/...-00001-of-00003.gguf` | Path to 177B GGUF shard 1 |
| `MOE_HOT` | `models/flashnext/experts.hot` | Path to hot-expert file |
| `HOST` / `PORT` | `0.0.0.0` / `8080` | Bind address & port |
| `CTX` | `32768` (177B) / `16384` (35B) | Context size (`-c`) |
| `PIN_CCX` | `1` | Pin `llama-server` to CCX0 L3 CPUs (`0` to disable) |
| `PROFILE` | `FAST` | `run-35b.sh` profile (`FAST` = IQ3_XXS, `QUALITY` = Q4_K_M + MTP) |

### Engine variables (`llama-moe-stream`)

| Variable | Default | Meaning |
|---|---|---|
| `LLAMA_MOE_STREAM_KEEP_MMAP` | `1` (on) | Keep loader's mmap so the 26.8 GiB PLE table stays lazy |
| `LLAMA_MOE_STREAM_HOT` | unset | Path to `experts.hot` (requires `<path>.idx`) |
| `LLAMA_MOE_STREAM_HEAT` | unset | Path to persisted v2 expert ranking (`expert.heat`) |
| `LLAMA_MOE_STREAM_URING` | `1` (on) | Use Linux `io_uring` (`IORING_OP_READ_FIXED`) for cold misses; `0` falls back to worker `pread` |
| `LLAMA_MOE_STREAM_RECLAIM` | `1` (on) | Drop GPU-uploaded non-expert weights & L1-warmed slabs from host page cache via `POSIX_FADV_DONTNEED` |
| `LLAMA_MOE_STREAM_DMA_LATENCY_US` | `5` | PM QoS `/dev/cpu_dma_latency` target in µs (`-1` disables) |
| `LLAMA_MOE_STREAM_WARM_GB` | `0` | Optional extra GiB of cold-first page-cache warm at startup |
| `LLAMA_MOE_STREAM_DEBUG` | `0` | Print per-32-token hit rate, stall, `io_uring`, hot-DMA, and latency bucket stats to `stderr` |
| `LLAMA_MOE_STREAM_TRACE` | unset | Dump binary decode routing trace for offline analysis (`bench/policy.py`, `bench/alloc.py`) |
| `LLAMA_MOE_STREAM_NOWAIT` | `0` | **Diagnostic only:** skip all I/O and map misses to resident slots (measures pure GPU compute ceiling) |

---

## 9. If you cloned this / Building from source

### NixOS / Nix Flakes

```bash
nix build                                    # builds ./result/bin/llama-server & llama-bench
nix develop                                  # drops into devShell with CUDA 12.8+, liburing, cmake, ninja
```

To override CPU or GPU architecture in Nix:

```nix
hashyy.packages.x86_64-linux.llama-moestream.override {
  cpuArch = "znver3";   # default: "znver1" (Ryzen 1500X)
  cudaArch = "120";     # default: "120" (RTX 5070 Blackwell)
}
```

### Standalone CMake + Ninja (`build-moestream.sh`)

```bash
# Clones ggml-org/llama.cpp @ 2efe7f1d41f5c7403387e4e8fe1fa02a81e126ba into src/lcpp,
# applies patches/0001-moe-stream-linux-nixos.patch, and builds llama-server + llama-bench:
./build-moestream.sh

# Fast incremental rebuild while hacking on src/lcpp:
./build-moestream.sh --incremental
```

---

## 10. Troubleshooting

- **`could not cudaHostRegister experts.hot ... check RLIMIT_MEMLOCK` in logs:**
  `ulimit -l` is too small (Linux defaults to 64 KiB–8 MiB). Enable `services.hashyy.enable = true`
  on NixOS or set `memlock unlimited` in `/etc/security/limits.conf` (and `LimitMEMLOCK=infinity`
  for systemd services). Run `./diag.sh` to verify.
- **Output is `!!!!!!!!` or fails `bench/qual.py`:**
  `experts.hot` is stale or mismatched against the GGUF shards. Test with `MOE_HOT=/nonexistent ./run-full177b.sh`,
  then rebuild `experts.hot` with `python3 bench/mkhot.py`.
- **VRAM allocation failure or sudden slowdown:**
  Another process is using RTX 5070 VRAM. Check `nvidia-smi` (headless idle should be `<20 MiB`)
  or lower `MOE_CACHE=6.5G ./run-full177b.sh`.

---

## 11. What did not work (historical record)

See [`alreadyTried`](alreadyTried) and [`bench/FINDINGS.md`](bench/FINDINGS.md) for full data:
- **MTP speculation on 177B** (no `nextn` block in GGUF) and **MTP on 35B IQ3_XXS** (`0.97×`, compute-bound).
- **Lossless slab compression** (`zlib-1` = `1.052×`, `lzma-1` = `0.995×` — `IQ3_XXS` is at entropy; this is also why `zramSwap` must be off).
- **ARC / 2Q / static L1 replacement** (LRU ties or beats every online policy; Belady is `82.6%`).
- **Cross-layer router prefetch** (`39%` recall with `5.9` wasted fetches/layer-token).
- **REAP-pruned 177B variants** (damaged factual recall — rejected on quality).

---

## 12. Target hardware & BIOS notes

```
CPU  : AMD Ryzen 5 1500X (Summit Ridge, znver1, 4C/8T across 2×2C CCXs, PCIe Gen3 x16)
RAM  : 32 GB DDR4 (enable XMP / DOCP in BIOS! Host DRAM + Infinity Fabric clock = FCLK = MEMCLK)
GPU  : NVIDIA GeForce RTX 5070 12 GB (Blackwell sm_120, headless, 0 MiB display VRAM)
SSD  : 500 GB+ SATA AHCI SSD (NCQ depth 32, mq-deadline, read_ahead_kb=16)
OS   : NixOS (nixos-unstable, open NVIDIA kernel module, Linux io_uring + 2 MiB THP)
```

> **Single highest-leverage BIOS setting on Ryzen 1500X:** Enable **XMP / DOCP** (e.g. DDR4-2933 or
> DDR4-3200 — Zen 1's memory controller often tops out at 2933–3200 MT/s even on 3600 kits). On
> Zen 1, Infinity Fabric clock (`FCLK`) is locked `1:1` to DRAM clock, so raising DDR4 from 2133/2400
> to 2933/3200 simultaneously boosts both host DRAM DMA bandwidth and cross-CCX / PCIe root-complex
> throughput for free.

Raw historical logs & analysis: [`alreadyTried`](alreadyTried) · [`bench/FINDINGS.md`](bench/FINDINGS.md) ·
[`RESULTS.md`](RESULTS.md) · [`bench/results.jsonl`](bench/results.jsonl)
