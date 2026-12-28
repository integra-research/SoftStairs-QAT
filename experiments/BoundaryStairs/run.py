"""Sequential Qwen comparison after the shared BL matrix."""
import argparse
from contextlib import contextmanager
import fcntl
import gc
import itertools
import json
import math
import os
import shutil
import signal
import subprocess
from pathlib import Path

import torch

from experiments.BL import runner
from .method import Stairs
from .supervise import BASE, OUT, GPU, gpu_idle
from .task import LAYERS, TOKENS, build

ROOT = Path(__file__).resolve().parent
BL = "789041c4c9a556ef7a24840a77ee17457eb2892b"
PROFILES = list(itertools.product((0.25, 0.5), (1, 2)))


def baseline():
    args = argparse.Namespace(hypothesis=ROOT.parent/"EXP-BL-Qwen"/"hypothesis.md", smoke=False)
    return list(runner.plans(args, None))


def matrix(profile=None):
    pilot = profile is None
    for spec, _, method, cfg, bits, seed in baseline():
        if method != "torchqat" or (pilot and seed):
            continue
        for alpha, power in (PROFILES if pilot else [(None, 1), profile]):
            name = "softstairs" if alpha is None else "boundary"
            steps = 500 if pilot else 8000
            run = dict(spec, id="EXP-Stairs" + ("-pilot" if pilot else ""), steps=steps,
                       validation_only=pilot, seeds=[0] if pilot else spec["seeds"],
                       methods={name: dict(alpha=alpha, distance_power=power)}, baseline=BL)
            yield run, ROOT/"task.py", name, dict(cfg, alpha=alpha, distance_power=power,
                                                steps=steps), bits, seed


def verify_bl(folder):
    expected = {(m,b,s): (spec, cfg) for spec,_,m,cfg,b,s in baseline()}
    for path in folder.glob("*/run.json"):
        meta = json.loads(path.read_text())
        key = meta["method"], meta["bits"], meta["seed"]
        if (meta["commit"] != BL or meta["status"] != "completed" or meta["steps"] != 8000
                or meta["experiment"] != "EXP-BL-Qwen" or meta["layers"] != LAYERS
                or meta["data_version"]["token_sha256"] != TOKENS
                or (meta["hypothesis"], meta["config"]) != expected.pop(key, None)
                or meta["run_id"] != path.parent.name or meta["best_epoch"] != 0
                or meta["data_version"]["model"] != meta["hypothesis"]["revision"]
                or meta["data_version"]["sources"] != meta["hypothesis"]["sources"]):
            raise ValueError(path)
        with path.with_name("metrics.jsonl").open() as stream:
            for step in range(1, 8001):
                row = json.loads(stream.readline())
                if (row["split"] != "train" or row["step"] != step or row["epoch"] != 0
                        or not math.isfinite(row["loss"]) or row["lr"] != meta["config"]["lr"]):
                    raise ValueError((path, step))
            val = json.loads(stream.readline())
            if (stream.read() or val["split"] != "validation" or val["step"] != 8000
                    or val["epoch"] != 0):
                raise ValueError(path)
        for row in (val, json.loads(path.with_name("test.json").read_text())):
            if row["count"] != 65408 or not all(math.isfinite(row[k]) for k in ("score", "loss")):
                raise ValueError(path)
        if path.with_name("best.pt").stat().st_size == 0:
            raise ValueError(path)
    if expected:
        raise ValueError(f"Missing BL runs: {list(expected)}")


def resource_check():
    gc.collect()
    torch.cuda.empty_cache()
    def query(fields):
        return subprocess.check_output(["nvidia-smi", "--query-gpu="+fields,
                                        "--format=csv,noheader,nounits"], text=True).strip()
    uuid, free, util = query("uuid,memory.free,utilization.gpu").split(", ")
    print(uuid, free, util, flush=True)
    if uuid != GPU or int(free) < 40000 or int(util):
        raise RuntimeError("GPU busy or unexpected device")
    if shutil.disk_usage(ROOT).free < 8 * 2**30:
        raise RuntimeError("Insufficient checkpoint space")


def select(scores):
    if set(scores) != set(PROFILES) or any(set(v) != {2,4} for v in scores.values()):
        raise ValueError("Incomplete pilot matrix")
    return min(PROFILES, key=lambda p: sum(scores[p].values()))


@contextmanager
def ready():
    OUT.mkdir(exist_ok=True)
    with (BASE/"queue.lock").open("r") as lock, (OUT/"queue.lock").open("a") as own:
        for f in (lock, own):
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit(f"Queue lock held: {f.name}")
        verify_bl(BASE)
        if any(OUT.glob("*/run.json")) or (OUT/"selection.json").exists():
            raise RuntimeError("Review existing runs before scheduling")
        yield


def queue():
    with ready():
        if not gpu_idle():
            raise RuntimeError("GPU busy")
        print("pid", os.getpid(), flush=True)
        scores = {p: {} for p in PROFILES}
        for plan in matrix():
            resource_check()
            path = runner.execute(plan, torch.device("cuda:0"), Stairs)
            val = json.loads((path/"metrics.jsonl").read_text().splitlines()[-1])
            cfg = plan[3]
            scores[cfg["alpha"], cfg["distance_power"]][plan[4]] = val["score"]
        profile = select(scores)
        runner.write(OUT/"selection.json", dict(profile=profile, scores={str(k):v for k,v in scores.items()}))
        for plan in matrix(profile):
            resource_check()
            runner.execute(plan, torch.device("cuda:0"), Stairs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "check-data", "verify-bl", "preflight", "queue"])
    action = parser.parse_args().action
    signal.signal(signal.SIGTERM, runner.interrupt)
    if action == "plan":
        for plan in matrix():
            print(plan[0]["id"], *plan[2:])
        print("Then 12 full runs with the validation winner and normalized SoftStairs")
    elif action == "verify-bl":
        verify_bl(BASE)
    elif action == "preflight":
        with ready():
            if not gpu_idle():
                raise RuntimeError("GPU busy")
            resource_check()
            print("Ready")
    elif action == "check-data":
        model, names, loaders, _, version = build(baseline()[0][0], 0, torch.device("cpu"))
        print(len(names), list(map(len, loaders)), version)
    else:
        queue()
