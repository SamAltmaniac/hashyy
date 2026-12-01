#!/usr/bin/env python3
"""Where everything lives on Linux / NixOS, resolved instead of hardcoded.

Resolution order:
    ROOT  : $MOE_ROOT, else parent of bench/
    EXE   : $MOE_SERVER / $LLAMA_SERVER_EXE
            -> $ROOT/result/bin/llama-server              (nix build output)
            -> $ROOT/src/lcpp/build-ms/bin/llama-server   (local CMake+Ninja build)
            -> PATH lookup for llama-server
    MODEL : $MOE_MODEL, else $ROOT/models/flashnext/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf
    HOT   : $MOE_HOT, else $ROOT/models/flashnext/experts.hot
"""
import os
import shutil
import subprocess
import time

ROOT = os.environ.get("MOE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BENCH = os.path.join(ROOT, "bench")
LOGD  = os.path.join(BENCH, "logs")


def _resolve_exe():
    env_exe = os.environ.get("MOE_SERVER") or os.environ.get("LLAMA_SERVER_EXE")
    if env_exe:
        return env_exe
    for cand in (
        os.path.join(ROOT, "result", "bin", "llama-server"),
        os.path.join(ROOT, "src", "lcpp", "build-ms", "bin", "llama-server"),
    ):
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    which_exe = shutil.which("llama-server")
    if which_exe:
        return which_exe
    return os.path.join(ROOT, "src", "lcpp", "build-ms", "bin", "llama-server")


EXE = _resolve_exe()

MODEL = os.environ.get("MOE_MODEL") or os.path.join(
    ROOT, "models", "flashnext", "Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00003.gguf"
)

HOT = os.environ.get("MOE_HOT") or os.path.join(ROOT, "models", "flashnext", "experts.hot")
HEAT_TRAIN = os.path.join(BENCH, "expert_train.heat")


def kill_server(timeout_s=60):
    """Terminate any lingering llama-server processes cleanly before starting a benchmark."""
    subprocess.run(["pkill", "-TERM", "-x", "llama-server"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < min(5.0, timeout_s):
        r = subprocess.run(["pgrep", "-x", "llama-server"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0:
            return
        time.sleep(0.25)
    subprocess.run(["pkill", "-KILL", "-x", "llama-server"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    while time.time() - t0 < timeout_s:
        r = subprocess.run(["pgrep", "-x", "llama-server"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode != 0:
            return
        time.sleep(0.5)
    raise RuntimeError("llama-server processes refused to exit")


def proc_mem_stats():
    """Return (srv_rss_bytes, srv_anon_bytes, pagecache_bytes, committed_bytes, avail_bytes)."""
    meminfo = {}
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                meminfo[parts[0].rstrip(":")] = int(parts[1]) * 1024
    cached = meminfo.get("Cached", 0)
    committed = meminfo.get("Committed_AS", 0)
    avail = meminfo.get("MemAvailable", 0)

    rss = 0
    anon = 0
    r = subprocess.run(["pgrep", "-x", "llama-server"], capture_output=True, text=True)
    for tok in r.stdout.split():
        try:
            with open(f"/proc/{int(tok)}/status", "r", encoding="utf-8") as sf:
                for line in sf:
                    if line.startswith("VmRSS:"):
                        rss += int(line.split()[1]) * 1024
                    elif line.startswith("RssAnon:"):
                        anon += int(line.split()[1]) * 1024
        except OSError:
            pass
    return rss, anon, cached, committed, avail


def check(what=("exe", "model")):
    """Fail early and legibly instead of 600 s into a sweep."""
    missing = []
    if "exe" in what and not os.path.exists(EXE):
        missing.append("server binary: %s  (run 'nix build' or './build-moestream.sh', or set $MOE_SERVER)" % EXE)
    if "model" in what and not os.path.exists(MODEL):
        missing.append("model: %s  (download with ./scripts/dl_full.sh, or set $MOE_MODEL)" % MODEL)
    if missing:
        raise SystemExit("cannot start:\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    for k in ("ROOT", "BENCH", "EXE", "MODEL", "HOT", "HEAT_TRAIN"):
        v = globals()[k]
        print("%-10s %s%s" % (k, v, "" if os.path.exists(v) else "   [missing]"))
