"""Wait outside the BL lock and CUDA runtime. Stop on incomplete or failed BL."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE = Path("/workspace/BL-789041c/experiments/EXP-BL-Qwen/artifacts")
OUT = Path(__file__).resolve().parent/"artifacts"
GPU = "GPU-788e3832-072e-5370-111a-63745bfb5435"


def gpu_idle():
    def query(field):
        return subprocess.check_output(["nvidia-smi", field, "--format=csv,noheader,nounits"],
                                       text=True).strip()
    uuid, free, util = query("--query-gpu=uuid,memory.free,utilization.gpu").split(", ")
    if uuid != GPU:
        raise RuntimeError(uuid)
    return int(free) >= 40000 and int(util) == 0 and not query("--query-compute-apps=pid")


def waiting(pid):
    runs = list(BASE.glob("*/run.json"))
    for path in runs:
        if json.loads(path.read_text())["status"] not in ("running", "completed"):
            raise RuntimeError(f"BL failed: {path}")
    proc = Path("/proc")/str(pid)
    if proc.exists() and (proc/"stat").read_text().split(") ")[-1][0] != "Z":
        print(time.strftime("%FT%T"), "waiting for BL", pid, "runs", len(runs), flush=True)
        return True
    return False


def supervise(pid):
    OUT.mkdir(exist_ok=True)
    with (OUT/"supervisor.lock").open("a") as own:
        fcntl.flock(own, fcntl.LOCK_EX | fcntl.LOCK_NB)
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        print("supervisor", os.getpid(), head, flush=True)
        while waiting(pid):
            time.sleep(60)
        cmd = [sys.executable, "-u", "-m", "experiments.BoundaryStairs.run"]
        subprocess.run(cmd + ["verify-bl"], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
        while not gpu_idle():
            print(time.strftime("%FT%T"), "waiting for GPU", flush=True)
            time.sleep(60)
        if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != head:
            raise RuntimeError("Checkout changed")
        subprocess.run(["git", "diff", "--exit-code", "HEAD"], check=True)
        subprocess.run(cmd + ["preflight"], check=True)
        with (OUT/"queue.log").open("a") as log:
            job = subprocess.Popen(cmd + ["queue"], stdout=log, stderr=subprocess.STDOUT)
            print("queue", job.pid, flush=True)
            raise SystemExit(job.wait())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("bl_pid", type=int)
    supervise(parser.parse_args().bl_pid)
