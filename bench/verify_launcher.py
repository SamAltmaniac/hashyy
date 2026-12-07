#!/usr/bin/env python3
"""Start run-full177b.sh exactly as the user would, measure decode, then stop it.

Checks the shipped shell launcher directly, not the benchmark harness, so any flag or
environment bug in run-full177b.sh is caught immediately.
"""
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _root import LOGD, ROOT, kill_server  # noqa: E402

SH   = os.path.join(ROOT, "run-full177b.sh")
PORT = int(os.environ.get("PORT", "8080"))
URL  = f"http://127.0.0.1:{PORT}"
LOG  = os.path.join(ROOT, "bench", "launcher_check.log")

PROMPTS = [
    "Write a Python function that merges two sorted lists.",
    "What is the capital of Australia? Answer, then explain briefly.",
    "Explain the difference between TCP and UDP.",
    "Summarise what a B-tree is and when you would use one.",
]


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


kill_server()
lf = open(LOG, "wb")
p = subprocess.Popen([SH], stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
print("launched run-full177b.sh (pid %d)" % p.pid, flush=True)

t0 = time.time()
ready = False
while time.time() - t0 < 600:
    if p.poll() is not None:
        break
    try:
        with urllib.request.urlopen(URL + "/health", timeout=3) as r:
            if r.status == 200:
                ready = True
                break
    except Exception:
        time.sleep(3)
print("ready in %.0f s" % (time.time() - t0) if ready else "NEVER BECAME READY", flush=True)

vals, texts = [], []
if ready:
    for i, pr in enumerate(PROMPTS):
        r = post("/completion", {
            "prompt": pr, "n_predict": 128, "temperature": 0,
            "cache_prompt": False, "samplers": ["top_k", "temperature"], "top_k": 1,
        })
        t = r["timings"]
        vals.append(t["predicted_per_second"])
        texts.append(r.get("content", ""))
        print("  gen%d: %6.2f tok/s" % (i, t["predicted_per_second"]), flush=True)

try:
    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    p.wait(timeout=20)
except Exception:
    pass
kill_server()
lf.close()

if vals:
    print("\nrun-full177b.sh: median %.2f tok/s  (warm steady %.2f)"
          % (statistics.median(vals), max(vals)))
    os.makedirs(LOGD, exist_ok=True)
    out = os.path.join(LOGD, "out_launcher.txt")
    with open(out, "w", encoding="utf-8") as f:
        for i, t in enumerate(texts):
            f.write("--- gen%d | %s\n%s\n" % (i, PROMPTS[i], t))
    print("saved generations to", out)
else:
    print("no measurements taken")
    sys.exit(1)
