#!/usr/bin/env python3
"""Evict GGUF pages from the Linux page cache so each benchmark starts cold.

On Windows, unprivileged benchmarks had to allocate and dirty ~30 GiB of private RAM
to push GGUF pages off the standby list. On Linux, `posix_fadvise(..., POSIX_FADV_DONTNEED)`
unprivilegedly evicts clean file-backed pages for exact GGUF shards in milliseconds with
zero memory pressure and 0.00 GiB residual variance. If run as root, `/proc/sys/vm/drop_caches`
is also triggered after `os.sync()`.
"""
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _root import MODEL, ROOT  # noqa: E402


def mem_stats_mb():
    vals = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(":")] = int(parts[1]) / 1024.0
    return vals.get("MemAvailable", 0.0), vals.get("MemTotal", 0.0), vals.get("Cached", 0.0)


def avail_mb():
    avail, total, _ = mem_stats_mb()
    return avail, total


def standby_gib():
    _, _, cached_mb = mem_stats_mb()
    return cached_mb / 1024.0


def _target_files(paths=None):
    if paths:
        return [p for p in paths if os.path.isfile(p)]
    found = set()
    model_dir = os.path.dirname(MODEL)
    if os.path.isdir(model_dir):
        for p in glob.glob(os.path.join(model_dir, "*.gguf")):
            found.add(p)
    models_root = os.path.join(ROOT, "models")
    if os.path.isdir(models_root):
        for dirpath, _, filenames in os.walk(models_root):
            for fn in filenames:
                if fn.endswith(".gguf"):
                    found.add(os.path.join(dirpath, fn))
    return sorted(found)


def drop(floor_mb=1400, cap_gb=30, verbose=True, passes=1, paths=None):
    """Evict GGUF page-cache pages cleanly via POSIX_FADV_DONTNEED."""
    del floor_mb, cap_gb, passes  # kept for call-site compatibility with sweep.py / bench.py
    a0, total, c0 = mem_stats_mb()
    targets = _target_files(paths)
    advised_bytes = 0
    for p in targets:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                sz = os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                advised_bytes += sz
            finally:
                os.close(fd)
        except OSError as e:
            if verbose:
                print(f"dropcache: warning on {p}: {e}", flush=True)

    if os.geteuid() == 0:
        try:
            os.sync()
            with open("/proc/sys/vm/drop_caches", "w", encoding="utf-8") as f:
                f.write("1\n")
        except OSError:
            pass

    a1, _, c1 = mem_stats_mb()
    if verbose:
        print(
            "dropcache: POSIX_FADV_DONTNEED on %d file(s) (%.2f GiB) | "
            "Cached %.0f -> %.0f MiB | MemAvailable %.0f -> %.0f MiB (of %.0f MiB)"
            % (len(targets), advised_bytes / (1 << 30), c0, c1, a0, a1, total),
            flush=True,
        )
    return advised_bytes


if __name__ == "__main__":
    extra_paths = sys.argv[1:] if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) else None
    drop(paths=extra_paths)
