#!/usr/bin/env python3
"""A/B test multi-token prediction (--spec-type draft-mtp) against greedy decode."""
import json
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.environ.get("MOE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bench"))
from _root import EXE  # noqa: E402

M = os.environ.get("MTP_MODEL") or (sys.argv[1] if len(sys.argv) > 1 else "")
if not M:
    raise SystemExit("usage: mtp_ab.py <path-to-gguf> (or set $MTP_MODEL)")

PORT = 8099
BASE = [EXE, "-m", M, "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-c", "4096", "--port", str(PORT), "--host", "127.0.0.1"]
P = ("Write a complete Python implementation of a red-black tree with insert, delete, search "
     "and inorder traversal, with docstrings and unit tests.")


def req(path, payload=None, t=600):
    u = f"http://127.0.0.1:{PORT}{path}"
    d = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(u, data=d, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=t) as resp:
        return json.load(resp)


def run(label, extra):
    p = subprocess.Popen(BASE + extra, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            time.sleep(1)
            try:
                if req("/health", t=3).get("status") == "ok":
                    break
            except Exception:
                pass
        else:
            print(label, "SERVER TIMEOUT")
            return
        r = None
        for _ in (1, 2):  # warm, then measured
            r = req("/completion", {"prompt": P, "n_predict": 300, "temperature": 0, "seed": 1}, t=600)
        t = r["timings"]
        extras = {k: v for k, v in t.items() if "draft" in k.lower() or "accept" in k.lower()}
        print(f"{label:34s} {t['predicted_per_second']:6.2f} tok/s  "
              f"(pp {t['prompt_per_second']:.0f})  {extras}")
    finally:
        p.terminate()
        try:
            p.wait(30)
        except Exception:
            p.kill()
        time.sleep(2)


if __name__ == "__main__":
    run("baseline (no spec)", [])
    run("MTP n-max=3", ["--spec-type", "draft-mtp"])
    run("MTP n-max=5", ["--spec-type", "draft-mtp", "--spec-draft-n-max", "5"])
