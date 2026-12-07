#!/usr/bin/env python3
"""Reproducible tok/s harness for the streamed 177B on Linux / NixOS.

One server process per config, fixed prompt set, fixed n_predict; warmup gens discarded,
median of the rest reported and appended to bench/results.jsonl.
"""
import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _root import EXE, LOGD, MODEL, ROOT, kill_server  # noqa: E402
import dropcache  # noqa: E402

PORT = 8099
URL  = f"http://127.0.0.1:{PORT}"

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


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early, rc={proc.returncode}")
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            time.sleep(2)
    raise RuntimeError("server never became ready")


def gen(prompt, npred):
    r = post("/completion", {
        "prompt": prompt, "n_predict": npred,
        "temperature": 0, "cache_prompt": False,
        "samplers": ["top_k", "temperature"], "top_k": 1,
    })
    t = r["timings"]
    return t["predicted_per_second"], t["predicted_n"], t.get("prompt_per_second", 0), r.get("content", "")


def run(name, extra_args, extra_env, warm, meas, npred, logdir, cold=False):
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.update(extra_env)
    args = [
        EXE, "-m", MODEL,
        "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ub", "256", "-c", "4096", "--jinja",
        "--host", "127.0.0.1", "--port", str(PORT), "--no-warmup",
    ] + extra_args

    os.makedirs(logdir, exist_ok=True)
    kill_server()
    if cold:
        dropcache.drop()
    logp = os.path.join(logdir, f"srv_{name}.log")
    print(f"\n=== {name} ===")
    print("  env :", " ".join(f"{k}={v}" for k, v in extra_env.items()) or "(none)")
    print("  args:", " ".join(extra_args))
    with open(logp, "wb") as lf:
        p = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        try:
            load = wait_ready(p)
            print(f"  ready in {load:.0f}s")
            vals = []
            texts = []
            for i in range(warm + meas):
                pr = PROMPTS[i % len(PROMPTS)]
                tps, n, pps, txt = gen(pr, npred)
                texts.append(txt)
                tag = "warm" if i < warm else "MEAS"
                print(f"  [{tag}] gen{i}: {tps:6.2f} tok/s  ({n} tok, pp {pps:.1f})")
                if i >= warm:
                    vals.append(tps)
            with open(os.path.join(logdir, f"out_{name}.txt"), "w", encoding="utf-8") as tf:
                for i, t in enumerate(texts):
                    tf.write("--- gen%d | %s\n%s\n" % (i, PROMPTS[i % len(PROMPTS)], t))
            med = statistics.median(vals)
            print(f"  --> {name}: median {med:.2f} tok/s  min {min(vals):.2f} max {max(vals):.2f}")
            return med, vals
        finally:
            try:
                p.send_signal(signal.SIGTERM)
                p.wait(timeout=15)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
            kill_server()
            time.sleep(2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--args", default="")
    ap.add_argument("--env", default="")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--meas", type=int, default=4)
    ap.add_argument("--npred", type=int, default=128)
    ap.add_argument("--logdir", default=LOGD)
    ap.add_argument("--cold", action="store_true", help="evict GGUF page cache before starting the server")
    a = ap.parse_args()
    ee = {}
    for kv in a.env.split(";"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            ee[k.strip()] = v.strip()
    med, vals = run(a.name, a.args.split(), ee, a.warm, a.meas, a.npred, a.logdir, a.cold)
    with open(os.path.join(ROOT, "bench", "results.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "name": a.name, "args": a.args, "env": a.env, "cold": a.cold,
            "median": med, "vals": vals, "npred": a.npred,
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        }) + "\n")
