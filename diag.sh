#!/usr/bin/env bash
# Linux / NixOS host diagnostic & tuning verifier for MoE streaming
# Checks every kernel, PAM, CPU CCX, RAM, GPU PCIe, and SATA/NVMe setting that moves tok/s.
set -uo pipefail

ok()   { printf "  [ OK ] %s\n" "$*"; }
warn() { printf "  [WARN] %s\n" "$*"; }
info() { printf "  [INFO] %s\n" "$*"; }

echo "=== CPU & CCX Topology ==="
MODEL_NAME="$(awk -F: '/model name/{gsub(/^ +/,"",$2); print $2; exit}' /proc/cpuinfo 2>/dev/null || echo unknown)"
info "CPU: $MODEL_NAME ($(nproc) logical CPUs)"
if [ -r /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list ]; then
  info "CCX0 L3 shared CPUs: $(cat /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list)"
fi
GOV="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
if [ "$GOV" = "performance" ]; then ok "CPU governor: $GOV"; else warn "CPU governor is '$GOV' (want 'performance')"; fi

CMDLINE="$(cat /proc/cmdline 2>/dev/null || true)"
if [[ "$CMDLINE" == *"iommu=pt"* ]]; then ok "Kernel cmdline has iommu=pt (zero Zen 1 IOTLB DMA tax)"; else warn "Missing 'iommu=pt' in /proc/cmdline (enable services.hashyy.enable in NixOS)"; fi
if [ -w /dev/cpu_dma_latency ]; then ok "/dev/cpu_dma_latency is writable (C6 wake latency guard active)"; else warn "/dev/cpu_dma_latency not writable by $(whoami) (C6 wake adds ~2-4 ms/tok)"; fi

echo ""
echo "=== Memory, Hugepages & Memlock ==="
awk '/MemTotal|MemAvailable|Cached|SwapTotal/ {printf "  [INFO] %-16s %8.2f GiB\n", $1, $2/1048576}' /proc/meminfo
MEMLOCK="$(ulimit -l)"
if [ "$MEMLOCK" = "unlimited" ]; then
  ok "ulimit -l (RLIMIT_MEMLOCK): unlimited (19+ GiB experts.hot + io_uring fixed buffers supported)"
else
  warn "ulimit -l is ${MEMLOCK} KiB (need 'unlimited' to lock experts.hot; enable services.hashyy.enable)"
fi
THP="$(cat /sys/kernel/mm/transparent_hugepage/enabled 2>/dev/null || echo unknown)"
if [[ "$THP" == *"[madvise]"* ]] || [[ "$THP" == *"[always]"* ]]; then
  ok "Transparent Huge Pages: $THP"
else
  warn "Transparent Huge Pages: $THP (want [madvise] so experts.hot uses 2 MiB hugepages)"
fi
if grep -q "/dev/zram" /proc/swaps 2>/dev/null; then
  warn "zram swap is active (IQ3/IQ2 slabs are uncompressible; disable zramSwap to save RAM + CPU)"
else
  ok "No zram swap stealing host page cache"
fi

echo ""
echo "=== Storage Queues (SATA AHCI NCQ / NVMe) ==="
for q in /sys/block/sd*/queue /sys/block/nvme*n*/queue; do
  [ -d "$q" ] || continue
  dev="$(basename "$(dirname "$q")")"
  rot="$(cat "$q/rotational" 2>/dev/null || echo ?)"
  [ "$rot" = "0" ] || continue
  sched="$(cat "$q/scheduler" 2>/dev/null || echo ?)"
  ra="$(cat "$q/read_ahead_kb" 2>/dev/null || echo ?)"
  nr="$(cat "$q/nr_requests" 2>/dev/null || echo ?)"
  ncq="$(cat "/sys/block/$dev/device/queue_depth" 2>/dev/null || echo n/a)"
  info "/dev/$dev: scheduler=$sched  read_ahead_kb=$ra  nr_requests=$nr  hw_queue_depth=$ncq"
  if [ "$ra" -gt 32 ] 2>/dev/null; then
    warn "/dev/$dev read_ahead_kb=$ra (>32 wastes SATA/NVMe bandwidth on cold 512 KiB slabs)"
  fi
done

echo ""
echo "=== NVIDIA GPU & PCIe Link ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,persistence_mode,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current,memory.used,memory.total --format=csv
else
  warn "nvidia-smi not found on PATH"
fi
