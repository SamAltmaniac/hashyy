#!/usr/bin/env python3
"""Measure Linux positional random-read throughput across queue depths (shared fd vs per-thread fd).

Unlike Windows synchronous `HANDLE`s (which serialize `ReadFile` on the file-object lock),
Linux `pread(2)` is lockless on the file descriptor offset and dispatches concurrent BIOs
to SATA AHCI NCQ (depth 32) or NVMe hardware queues. Tests both buffered (`O_RDONLY` +
`POSIX_FADV_RANDOM`) and `O_DIRECT` (4 KiB-aligned `mmap` buffers).
"""
import argparse
import ctypes
import mmap
import os
import random
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _root import ROOT  # noqa: E402

_libc = ctypes.CDLL("libc.so.6", use_errno=True)
_libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_longlong]
_libc.pread.restype = ctypes.c_ssize_t


def openf(path, direct=False):
    flags = os.O_RDONLY
    if direct and hasattr(os, "O_DIRECT"):
        flags |= os.O_DIRECT
    fd = os.open(path, flags)
    if not direct and hasattr(os, "posix_fadvise"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError:
            pass
    return fd


def bench(path, size, nthr, mode, seconds, direct=False):
    align = 4096
    size = ((size + align - 1) // align) * align
    fsz = os.path.getsize(path)
    if fsz <= size + align:
        raise ValueError(f"file {path} ({fsz} B) smaller than read block ({size} B)")
    max_blocks = (fsz - size) // align
    stop = time.monotonic() + seconds
    counts = [0] * nthr
    fds = [openf(path, direct)] if mode == "shared" else [openf(path, direct) for _ in range(nthr)]

    def work(i):
        fd = fds[0] if mode == "shared" else fds[i]
        mm = mmap.mmap(-1, size, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        buf_addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        rnd = random.Random(1234 + i)
        try:
            while time.monotonic() < stop:
                off = rnd.randrange(0, max_blocks) * align
                rc = _libc.pread(fd, ctypes.c_void_p(buf_addr), size, off)
                if rc < 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))
                counts[i] += 1
        finally:
            mm.close()

    t0 = time.monotonic()
    ts = [threading.Thread(target=work, args=(i,)) for i in range(nthr)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    dt = time.monotonic() - t0
    for fd in fds:
        os.close(fd)
    n = sum(counts)
    return n * size / dt / 1e9, n / dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--path",
        default=os.path.join(ROOT, "models", "flashnext", "Qwen3.8-Flash-Next-UD-IQ3_XXS-00002-of-00003.gguf"),
    )
    ap.add_argument("--secs", type=float, default=3.0)
    a = ap.parse_args()
    print("file: %s (%.2f GiB)" % (os.path.basename(a.path), os.path.getsize(a.path) / (1 << 30)))
    for label, direct in (("DIRECT", True), ("buffrd", False)):
        print("\n%s  size      shared-fd / per-thread-fd" % label)
        for size in (458752, 917504):
            row = ["  %s %4dKiB " % (label, size // 1024)]
            for nthr in (1, 4, 6, 12):
                try:
                    gs, _ = bench(a.path, size, nthr, "shared", a.secs, direct)
                    gp, _ = bench(a.path, size, nthr, "perthr", a.secs, direct)
                    row.append("t%-2d %.2f / %.2f GB/s " % (nthr, gs, gp))
                except OSError as e:
                    row.append("t%-2d n/a (%s) " % (nthr, e.strerror))
            print(" ".join(row))
