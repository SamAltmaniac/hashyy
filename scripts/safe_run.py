#!/usr/bin/env python3
"""Preflight-guarded llama-server launcher for Linux / NixOS.

Refuses configs that would exhaust RAM (such as --no-mmap or --mlock on a 76 GiB model
with 32 GB RAM), and kills the server if MemAvailable in /proc/meminfo drops below a floor
while running.
"""
import argparse
import glob
import os
import signal
import subprocess
import sys
import threading
import time

ROOT = os.environ.get("MOE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from _root import EXE as LLAMA  # noqa: E402

HEADROOM_GB   = 1.5   # Headless Linux/NixOS OS footprint (<500 MiB) + safety margin
FLOOR_GB      = 0.8   # Default MemAvailable floor in GiB (Linux page cache is included in MemAvailable)
FLOOR_STRIKES = 3     # Consecutive samples under floor before killing

# Flags that force the whole model into anonymous/locked RAM. Fatal if model > RAM.
FORBIDDEN_WHEN_OVERSIZED = {
    "--load-mode": {"dio", "none", "mlock", "mmap+mlock"},
    "--lazy-mode": {"off"},
}
FORBIDDEN_ALWAYS_WHEN_OVERSIZED = {"--no-mmap", "--mlock"}


def mem():
    """Return (MemTotal_GiB, MemAvailable_GiB) from /proc/meminfo."""
    vals = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemAvailable"):
                vals[parts[0].rstrip(":")] = int(parts[1]) * 1024
    return vals["MemTotal"] / (1 << 30), vals["MemAvailable"] / (1 << 30)


def model_bytes(path):
    """Sum all shards of a split GGUF."""
    d, base = os.path.dirname(path), os.path.basename(path)
    if "-00001-of-" in base:
        pat = base.replace("-00001-of-", "-*-of-")
        return sum(os.path.getsize(f) for f in glob.glob(os.path.join(d, pat)))
    return os.path.getsize(path)


def preflight(model, extra):
    total, avail = mem()
    size = model_bytes(model) / (1 << 30)
    usable = avail - HEADROOM_GB
    oversized = size > usable
    print(f"  model      : {size:.1f} GiB")
    print(f"  RAM        : {total:.1f} GiB total, {avail:.1f} GiB MemAvailable")
    print(f"  usable     : {usable:.1f} GiB (after {HEADROOM_GB:.1f} GiB headless OS headroom)")
    print(f"  oversized  : {'YES -> mmap / --moe-stream is MANDATORY' if oversized else 'no'}")
    if not oversized:
        return True
    toks = list(extra)
    for bad in FORBIDDEN_ALWAYS_WHEN_OVERSIZED:
        if bad in toks:
            print(f"\nREFUSED: {bad} with a model larger than RAM would allocate "
                  f"{size:.0f} GiB into {usable:.0f} GiB.")
            return False
    for flag, badvals in FORBIDDEN_WHEN_OVERSIZED.items():
        if flag in toks:
            v = toks[toks.index(flag) + 1] if toks.index(flag) + 1 < len(toks) else ""
            if v in badvals:
                print(f"\nREFUSED: {flag} {v} disables mmap/lazy loading. The model "
                      f"({size:.0f} GiB) does not fit in {usable:.0f} GiB of usable RAM.")
                return False
    if "--moe-stream" not in toks and "--moe-stream-cache" not in toks:
        print("  note       : pass --moe-stream --moe-stream-cache 7.2G for streamed MoE decode")
    return True


def watchdog(proc, stop):
    strikes = 0
    while not stop.is_set() and proc.poll() is None:
        _, avail = mem()
        if avail < FLOOR_GB:
            strikes += 1
            print(f"  [watchdog] MemAvailable {avail:.2f} GiB < {FLOOR_GB:.2f} GiB "
                  f"({strikes}/{FLOOR_STRIKES})", flush=True)
            if strikes >= FLOOR_STRIKES:
                print("  [watchdog] KILLING server to prevent Linux OOM", flush=True)
                proc.send_signal(signal.SIGKILL)
                return
        else:
            strikes = 0
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--floor-gb", type=float, default=FLOOR_GB,
                    help="kill server if MemAvailable stays under this floor in GiB")
    ap.add_argument("--strikes", type=int, default=FLOOR_STRIKES)
    args, extra = ap.parse_known_args()
    globals()["FLOOR_GB"] = args.floor_gb
    globals()["FLOOR_STRIKES"] = args.strikes
    print("preflight:")
    if not preflight(args.model, extra):
        print("\nNot launching.")
        sys.exit(2)
    cmd = [LLAMA, "-m", args.model] + extra
    print("\nlaunching:", " ".join(cmd), "\n")
    p = subprocess.Popen(cmd)
    stop = threading.Event()
    t = threading.Thread(target=watchdog, args=(p, stop), daemon=True)
    t.start()
    try:
        p.wait()
    except KeyboardInterrupt:
        p.send_signal(signal.SIGTERM)
        try:
            p.wait(timeout=15)
        except subprocess.TimeoutExpired:
            p.kill()
    finally:
        stop.set()


if __name__ == "__main__":
    main()
