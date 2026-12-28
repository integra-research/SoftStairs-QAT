"""Run one independent BL method or the matrix declared in an EXP hypothesis.
python -m experiments.BL.runner --smoke exercises all adapters on synthetic data.
Each method defaults to its own hypothesis.md. The shared CLI also accepts --hypothesis.
The EXP factory supplies splits, model, eligible layers and per-batch loss/score.
Writes run.json, metrics.jsonl, best.pt, test.json and logs beside the setup in artifacts/.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import platform
import importlib.metadata
import random
import re
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn

from .methods import Method

BASE = Path(__file__).resolve().parent
METHODS = ("torchqat", "trs", "qar", "resqadam")


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def synthetic(method, device):
    def split():
        return [(torch.rand(4, 3, 8, 8, device=device), torch.arange(4, device=device))
                for _ in range(2)]

    def batch(model, data):
        x, y = data
        out = model(x)
        return nn.functional.cross_entropy(out, y), (out.argmax(1)==y).float().mean(), len(y)

    model = nn.Sequential(nn.Conv2d(3,8,1), nn.ReLU(), nn.Conv2d(8,8,3,padding=1),
                          nn.BatchNorm2d(8), nn.ReLU(), nn.Flatten(), nn.Linear(512,128),
                          nn.ReLU(), nn.Linear(128,4))
    return model, ["2"] if method=="trs" else ["6","8"], (split(),split(),split()), batch, "synthetic-v1"


def plans(args, only):
    if args.smoke:
        spec = dict(id="SMOKE", seeds=[0], methods={m:{} for m in METHODS}, bits=[2,4],
                    epochs=1, metric="accuracy", direction="max")
        factory = None
    else:
        path = args.hypothesis.resolve()
        blocks = re.findall(r"^\x60{3}baseline-json\s*\n(.*?)^\x60{3}", path.read_text(), re.M|re.S)
        if len(blocks)!=1:
            raise ValueError("Expected exactly one baseline-json block in hypothesis.md")
        spec = json.loads(blocks[0])
        factory = path.with_name("task.py")
        local = path.parent.parent == BASE and path.parent.name in METHODS
        if local and set(spec["methods"]) != {path.parent.name}:
            raise ValueError("Local setup must match its baseline folder")
        if not factory.is_file() or (not local and path.parent.name != spec["id"]) or not spec["id"].startswith("EXP-"):
            raise ValueError("Expected a baseline or EXP hypothesis and adjacent task.py")
        for field in ("model","dataset","split","metric","direction","epochs","seeds","bits","methods"):
            if not spec.get(field):
                raise ValueError(field)
    if getattr(args, "pilot", False):
        if args.smoke or only != "qar" or spec["id"] != "EXP-QAR" or spec["steps"] != 8000:
            raise ValueError("--pilot requires the 8000-step QAR hypothesis")
        spec = dict(spec, id="EXP-QAR-pilot", steps=500, schedule_steps=8000, seeds=[0])
    if any(len(spec[key]) != len(set(spec[key])) for key in ("bits","seeds")):
        raise ValueError("Repeated bits or seeds")
    if spec["direction"] not in ("min","max") or spec["epochs"] < 1:
        raise ValueError("Invalid metric direction or epoch budget")
    if only and only not in spec["methods"]:
        raise ValueError("Method absent from hypothesis")
    for name in ([only] if only else spec["methods"]):
        if name not in METHODS:
            raise ValueError(name)
        cfg = json.loads((BASE/name/"config.json").read_text())
        changes = spec["methods"][name]
        if set(changes)-set(cfg):
            raise ValueError(f"Unknown settings for {name}")
        cfg.update(changes)
        if cfg["schedule"] not in ("constant","cosine","half_cosine"):
            raise ValueError("Invalid LR or schedule")
        if args.smoke and name=="resqadam":
            cfg.update(refresh=2, rank=4)
        for bits, seed in itertools.product(spec["bits"], spec["seeds"]):
            if args.smoke and name=="trs" and bits!=2:
                continue
            if bits not in (2,4) or (name=="trs" and bits!=2):
                raise ValueError(f"Unsupported bit width for {name}")
            lr = cfg["lr"]
            if isinstance(lr, dict):
                lr = lr.get(str(bits))
            if not isinstance(lr, (float, int)) or not math.isfinite(lr) or lr <= 0:
                raise ValueError(f"Invalid LR for {name} W{bits}")
            yield spec, factory, name, dict(cfg, lr=lr), bits, seed


@torch.no_grad()
def evaluate(model, loader, batch):
    model.eval()
    total = score = loss = 0.
    for data in loader:
        value, metric, count = batch(model, data)
        total += count
        score += float(metric)*count
        loss += float(value)*count
    if not total or not math.isfinite(score+loss):
        raise ValueError("Empty split or nonfinite evaluation")
    return dict(loss=loss/total, score=score/total, count=total)


def score(method, model, loader, batch):
    if not hasattr(method, "hard"):
        return evaluate(model,loader,batch)
    method.hard(True)
    try:
        result = evaluate(model,loader,batch)
    finally:
        method.hard(False)
    result["soft_score"] = evaluate(model,loader,batch)["score"]
    return result


def execute(plan, device, method_cls=Method):
    spec, factory, name, cfg, bits, seed = plan
    rid = f"{spec['id']}-w{bits}-s{seed}-{uuid4().hex[:10]}"
    owner = factory.parent if factory is not None else BASE/name
    if owner == BASE/name:
        rid = rid.removeprefix("EXP-")
    out = owner/"artifacts"/rid
    out.mkdir(parents=True)
    print(out, flush=True)
    meta = dict(run_id=rid, experiment=spec["id"], hypothesis=spec, config=cfg, method=name,
                bits=bits, seed=seed, status="running", device=str(device), torch=str(torch.__version__),
                python=platform.python_version(), cuda=torch.version.cuda, command=sys.argv)
    write(out/"run.json",meta)
    try:
        meta["packages"] = {p:importlib.metadata.version(p) for p in ("torch","numpy")}
        meta["commit"] = subprocess.check_output(["git","rev-parse","HEAD"],cwd=BASE,text=True).strip()
        paths = [*BASE.glob("*.py"),*BASE.glob("*/*.py"),BASE/name/"config.json"]
        if method_cls is not Method:
            paths[-1] = BASE/"torchqat"/"config.json"
            paths.extend(factory.parent.glob("*.py"))
        if factory:
            paths.extend([factory, factory.with_name("hypothesis.md")])
        meta["sha256"] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if device.type=="cuda":
            meta["gpu_uuid"] = str(getattr(torch.cuda.get_device_properties(device),"uuid","unknown"))
            meta["gpu"] = str(torch.cuda.get_device_properties(device))
            torch.cuda.reset_peak_memory_stats(device)
        if factory:
            module = importlib.util.spec_from_file_location("experiment_task",factory)
            task = importlib.util.module_from_spec(module)
            module.loader.exec_module(task)
            model, names, loaders, batch, version = task.build(spec, seed, device)
        else:
            model, names, loaders, batch, version = synthetic(name,device)
        train, val, test = loaders
        if not version:
            raise ValueError("Missing versioned data/split reference")
        meta.update(layers=names, data_version=version)
        write(out/"run.json",meta)
        model.to(device)
        method = method_cls(model,names,name,bits,cfg)
        steps = len(train)*spec["epochs"]
        schedule_steps = spec.get("schedule_steps", steps)
        best = None
        t = 0
        with (out/"metrics.jsonl").open("w") as log:
            for epoch in range(spec["epochs"]):
                model.train()
                method.observe(True)
                start = time.monotonic()
                units = 0
                for data in train:
                    model.zero_grad(set_to_none=True)
                    loss, _, count = batch(model,data)
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training loss")
                    loss.backward()
                    fraction = t/max(1,schedule_steps-1)
                    decay = {"constant":1., "cosine":.5+.5*math.cos(math.pi*fraction),
                             "half_cosine":.55+.45*math.cos(math.pi*min(1.,2*fraction))}[cfg["schedule"]]
                    t += 1
                    stats = method.update(t,cfg["lr"]*decay,decay)
                    units += count
                    print(json.dumps(dict(split="train",step=t,epoch=epoch,loss=float(loss.detach()),
                                          **stats),allow_nan=False),file=log,flush=True)
                if not units:
                    raise ValueError("Empty train loader")
                if device.type=="cuda":
                    torch.cuda.synchronize(device)
                elapsed = time.monotonic()-start
                speed = units/elapsed
                method.observe(False)
                metrics = score(method,model,val,batch)
                record = dict(split="validation",epoch=epoch,step=t,**metrics,units_per_s=speed,
                              optimizer_bytes=method.state_bytes(),
                              peak_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None)
                if method_cls is not Method:
                    record["train_seconds"] = elapsed
                print(json.dumps(record),file=log,flush=True)
                value = metrics["score"] * (1 if spec["direction"]=="max" else -1)
                if best is None or value > best:
                    best = value
                    meta["best_epoch"] = epoch
                    torch.save(model.state_dict(),out/"best.pt")
        if t != steps:
            raise ValueError("Actual step count differs from budget")
        model.load_state_dict(torch.load(out/"best.pt",map_location="cpu",weights_only=True))
        if not spec.get("validation_only"):
            write(out/"test.json",score(method,model,test,batch))
        meta.update(status="completed", steps=t)
    except BaseException as exc:
        meta["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        (out/"error.log").write_text(traceback.format_exc())
        raise
    finally:
        write(out/"run.json",meta)
    return out


def interrupt(signum, frame):
    raise KeyboardInterrupt


def main(only=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=only is None)
    source.add_argument("--smoke",action="store_true")
    source.add_argument("--hypothesis",type=Path)
    if only == "qar":
        parser.add_argument("--pilot", action="store_true",
                            help="First 500 steps of the 8000-step schedule, seed 0, W2 and W4")
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--plan",action="store_true")
    args = parser.parse_args()
    if only and not args.smoke and args.hypothesis is None:
        args.hypothesis = BASE/only/"hypothesis.md"
    signal.signal(signal.SIGTERM, interrupt)
    matrix = list(plans(args,only))
    for plan in matrix:
        if args.plan:
            print(plan[0]["id"], *plan[2:])
        else:
            execute(plan,torch.device(args.device))


if __name__=="__main__":
    main()
