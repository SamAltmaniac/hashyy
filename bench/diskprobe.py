#!/usr/bin/env python3
"""Measure how many bytes per generated token actually leave the SATA/NVMe SSD on Linux.

Reads `/proc/diskstats` across physical block devices (`sd[a-z]`, `nvme[0-9]+n[0-9]+`,
`vd[a-z]`) and `/proc/meminfo` (`MemAvailable`, `Cached`) every 0.5 s so physical SSD
traffic is separated unambiguously from OS page-cache hits:

    disk MiB/tok = (physical block-device read bytes during generation) / tokens generated

Run it against an already-running llama-server (default port 8099).
"""
import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request

RPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diskprobe_out.txt")

# Match whole physical drives only (exclude partition entries like sda1 or nvme0n1p1
# so reads are never double-counted).
_PHYS_DISK_RE = re.compile(r"^(sd[a-z]+|nvme\d+n\d+|vd[a-z]+|xvd[a-z]+)$")


def say(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    with open(RPT, "a", encoding="utf-8") as f:
        f.write(m + "\n")
        f.flush()


def post(url, path, payload, timeout=1200):
    req = urllib.request.Request(
        url + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _read_diskstats():
    """Return (total_read_bytes, total_read_ios) across physical disks."""
    rbytes = 0
    rios = 0
    with open("/proc/diskstats", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 7:
                continue
            dev = parts[2]
            if not _PHYS_DISK_RE.match(dev):
                continue
            rios += int(parts[3])
            rbytes += int(parts[5]) * 512  # Linux diskstats sectors are always 512-byte units
    return rbytes, rios


def _read_meminfo():
    """Return (avail_mib, cached_bytes)."""
    avail_kb = 0
    cached_kb = 0
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                avail_kb = int(line.split()[1])
            elif line.startswith("Cached:"):
                cached_kb = int(line.split()[1])
    return avail_kb / 1024.0, cached_kb * 1024.0


class Sampler(threading.Thread):
    """Samples Linux /proc/diskstats & /proc/meminfo every 0.5 s.

    Appends `(ts, read_bytes_per_sec, read_ops_per_sec, avail_mib, cached_bytes)` to `self.rows`.
    """

    def __init__(self, interval=0.5):
        super().__init__(daemon=True)
        self.interval = interval
        self.rows = []
        self.on = False
        self.stop_flag = False

    def run(self):
        prev_b, prev_io = _read_diskstats()
        prev_t = time.monotonic()
        while not self.stop_flag:
            time.sleep(self.interval)
            now_t = time.monotonic()
            cur_b, cur_io = _read_diskstats()
            dt = max(1e-6, now_t - prev_t)
            rb_s = max(0.0, (cur_b - prev_b) / dt)
            ro_s = max(0.0, (cur_io - prev_io) / dt)
            prev_b, prev_io, prev_t = cur_b, cur_io, now_t
            if self.on:
                avail_mib, cached_b = _read_meminfo()
                self.rows.append((time.time(), rb_s, ro_s, avail_mib, cached_b))


PROMPTS = [
    "Write a Python function that merges two sorted lists.",
    "Explain why the sky appears blue, in three sentences.",
    "List the first eight prime numbers and their sum.",
    "Summarise what a B-tree is and when you would use one.",
    "What is the capital of Australia? Answer, then explain briefly.",
    "Describe the difference between TCP and UDP.",
    "Write a short SQL query to find duplicate email addresses.",
    "Explain gradient descent to someone who knows basic calculus.",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--meas", type=int, default=4)
    ap.add_argument("--npred", type=int, default=128)
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.port}"

    s = Sampler()
    s.start()
    time.sleep(1.0)

    for i in range(a.warm):
        r = post(url, "/completion", {
            "prompt": PROMPTS[i % len(PROMPTS)], "n_predict": a.npred,
            "temperature": 0, "cache_prompt": False,
            "samplers": ["top_k", "temperature"], "top_k": 1,
        })
        say("  warm%d %.2f tok/s" % (i, r["timings"]["predicted_per_second"]))

    tot_tok = 0
    tps = []
    s.rows.clear()
    s.on = True
    t0 = time.time()
    for i in range(a.meas):
        pr = PROMPTS[(a.warm + i) % len(PROMPTS)]
        r = post(url, "/completion", {
            "prompt": pr, "n_predict": a.npred,
            "temperature": 0, "cache_prompt": False,
            "samplers": ["top_k", "temperature"], "top_k": 1,
        })
        t = r["timings"]
        tot_tok += t["predicted_n"]
        tps.append(t["predicted_per_second"])
        say("  meas%d %.2f tok/s (%d tok)" % (i, t["predicted_per_second"], t["predicted_n"]))
    s.on = False
    wall = time.time() - t0

    if not s.rows:
        print("no samples")
        sys.exit(1)
    dt = s.interval
    rbytes = sum(r[1] for r in s.rows) * dt
    rops = sum(r[2] for r in s.rows) * dt
    avail = sum(r[3] for r in s.rows) / len(s.rows)
    cached = sum(r[4] for r in s.rows) / len(s.rows) / (1 << 30)

    say("")
    say("wall %.1f s over %d samples, %d tokens, median %.2f tok/s" %
        (wall, len(s.rows), tot_tok, sorted(tps)[len(tps) // 2]))
    say("DISK read      : %8.2f MiB/tok   (%.2f GiB total, %.0f MB/s avg)" %
        (rbytes / (1 << 20) / tot_tok, rbytes / (1 << 30), rbytes / wall / 1e6))
    say("DISK read ops  : %8.1f /tok      (avg %.0f KiB per op)" %
        (rops / tot_tok, rbytes / max(1.0, rops) / 1024.0))
    say("mem available  : %8.0f MiB      pagecache %.2f GiB" % (avail, cached))
