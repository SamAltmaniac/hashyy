#!/usr/bin/env python3
"""Config sweep on Linux / NixOS: one server per config, fixed prompts, tok/s + real SSD traffic.

Writes every line to bench/sweep_out.txt as it goes, so a kill or detach never
loses the run. Pass --cold to evict GGUF pages via POSIX_FADV_DONTNEED before each server.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _root import EXE, HOT, LOGD, MODEL, ROOT, kill_server, proc_mem_stats  # noqa: E402
import dropcache  # noqa: E402
from diskprobe import PROMPTS, Sampler, post  # noqa: E402

PORT = 8099
URL  = f"http://127.0.0.1:{PORT}"
OUT  = os.path.join(ROOT, "bench", "sweep_out.txt")


def say(m):
    print(m, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(m + "\n")
        f.flush()


def expand(v):
    """Expand ${ROOT} and ${HOT} in cfg_*.json so configs travel between machines."""
    return v.replace("${ROOT}", ROOT).replace("${HOT}", HOT) if isinstance(v, str) else v


def kill():
    kill_server()


def wait_ready(p, timeout=900):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if p.poll() is not None:
            raise RuntimeError("server exited rc=%s" % p.returncode)
        try:
            with urllib.request.urlopen(URL + "/health", timeout=3) as r:
                if r.status == 200:
                    return time.time() - t0
        except Exception:
            time.sleep(2)
    raise RuntimeError("never ready")


BASE = [
    "-ngl", "99", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
    "-ub", "256", "-c", "4096", "--jinja", "--no-warmup",
    "--host", "127.0.0.1", "--port", str(PORT),
]


def run(name, extra_args, extra_env, warm, meas, npred, cold):
    # A measurement must never write the expert ranking: the server checkpoints it every
    # ~256 tokens, so a config that sets LLAMA_MOE_STREAM_HEAT would fold measured prompts
    # into the ranking that bench/mkhot.py later builds the hot file from.
    extra_env = {k: expand(v) for k, v in extra_env.items()}
    extra_args = [expand(a) for a in extra_args]
    if any("LLAMA_MOE_STREAM_HEAT" in k for k in extra_env):
        raise RuntimeError(
            "config %s sets LLAMA_MOE_STREAM_HEAT; a benchmark may not write "
            "the ranking it is later scored against" % name
        )
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["LLAMA_MOE_STREAM_KEEP_MMAP"] = "1"
    env["LLAMA_MOE_STREAM_DEBUG"] = "1"
    env.update(extra_env)

    kill()
    if cold:
        dropcache.drop()
    os.makedirs(LOGD, exist_ok=True)
    log = open(os.path.join(LOGD, "srv_%s.log" % name), "wb")
    base = list(BASE)
    if "-c" in extra_args:
        i = base.index("-c")
        del base[i : i + 2]
    args = [EXE, "-m", MODEL] + base + extra_args
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    s = Sampler()
    s.start()
    try:
        load = wait_ready(p)
        time.sleep(1.0)
        for i in range(warm):
            post(URL, "/completion", {
                "prompt": PROMPTS[i % len(PROMPTS)], "n_predict": npred,
                "temperature": 0, "cache_prompt": False,
                "samplers": ["top_k", "temperature"], "top_k": 1,
            })
        tps = []
        tok = 0
        s.rows.clear()
        s.on = True
        t0 = time.time()
        for i in range(meas):
            r = post(URL, "/completion", {
                "prompt": PROMPTS[(warm + i) % len(PROMPTS)], "n_predict": npred,
                "temperature": 0, "cache_prompt": False,
                "samplers": ["top_k", "temperature"], "top_k": 1,
            })
            t = r["timings"]
            tps.append(t["predicted_per_second"])
            tok += t["predicted_n"]
        s.on = False
        wall = time.time() - t0

        rss_b, anon_b, cached_b, commit_b, avail_b = proc_mem_stats()
        rb = sum(x[1] for x in s.rows) * s.interval
        ro = sum(x[2] for x in s.rows) * s.interval
        pc = sum(x[4] for x in s.rows) / max(1, len(s.rows)) / (1 << 30) if s.rows else cached_b / (1 << 30)
        med = statistics.median(tps)
        say(
            "%-16s load %3.0fs  med %6.2f tok/s  [%s]  disk %6.1f MiB/tok  %5.0f ops/tok  %4.0f MB/s  "
            "cache %.1f  srvRSS %.1f  srvAnon %.1f  commit %.1f  avail %.2f GiB"
            % (
                name, load, med, " ".join("%.1f" % v for v in tps),
                rb / (1 << 20) / tok, ro / tok, rb / wall / 1e6,
                pc, rss_b / (1 << 30), anon_b / (1 << 30), commit_b / (1 << 30), avail_b / (1 << 30),
            )
        )
        return med
    finally:
        s.stop_flag = True
        try:
            p.terminate()
            p.wait(timeout=10)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        log.close()
        kill()
        time.sleep(1.5)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--meas", type=int, default=3)
    ap.add_argument("--npred", type=int, default=128)
    ap.add_argument("--cfg", required=True, help="path to a json list of {name,args,env}")
    a = ap.parse_args()
    with open(a.cfg, "r", encoding="utf-8") as cf:
        cfgs = json.load(cf)
    say("=== sweep %s  cold=%s warm=%d meas=%d ===" % (time.strftime("%H:%M:%S"), a.cold, a.warm, a.meas))
    for c in cfgs:
        try:
            run(c["name"], c.get("args", "").split(), c.get("env", {}), a.warm, a.meas, a.npred, a.cold)
        except Exception as e:
            say("%-16s FAILED: %r" % (c["name"], e))
    say("=== done ===")
