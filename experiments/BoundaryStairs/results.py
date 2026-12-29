"""Validate the pinned Qwen runs before reporting paired test NLL."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import fmean, stdev

from experiments.BL.results import read_run, require
from .run import BASE, BL, PROFILES, ROOT, baseline, matrix, select, verify_bl
from .task import LAYERS, TOKENS, WEIGHTS

STAIRS = "6fa69f647e68fa40afe2a4a8f3df48f16e4ea7e6"
QAR = "ca1034428679d1358c86d2c406e95b5c04b45c29"
DIAGNOSTICS = ("transition_rate", "rounding_mae", "clipping_mae", "edge_rate", "grad_rms")


def load(path):
    return json.loads(path.read_text())


def read(folder, plan, commit):
    spec, _, method, cfg, bits, seed = plan
    meta = load(folder/"run.json")
    pilot = spec.get("validation_only", False)
    stairs = commit == STAIRS
    steps = spec["steps"]
    version = dict(model=spec["revision"], sources=spec["sources"], token_sha256=TOKENS)
    if stairs:
        version["weights_sha256"] = WEIGHTS
    if pilot:
        version["prefix_blocks"] = steps
    expected = dict(run_id=folder.name, experiment=spec["id"], hypothesis=spec, method=method,
                    bits=bits, seed=seed, steps=steps, best_epoch=0, config=cfg, commit=commit,
                    layers=LAYERS, data_version=version, status="completed")
    for key, value in expected.items():
        require(meta[key] == value, f"{folder}: {key}")
    require(meta["device"].startswith("cuda") and meta["gpu"] and meta["gpu_uuid"], folder)
    row = {k: meta[k] for k in ("run_id", "method", "bits", "seed", "commit", "config",
                               "steps", "status", "data_version", "best_epoch", "device")}
    row.update(gpu=meta.get("gpu"), gpu_uuid=meta.get("gpu_uuid"), curve=[])
    losses = []
    with (folder/"metrics.jsonl").open() as stream:
        for i in range(1, steps + 1):
            point = json.loads(stream.readline())
            require(point["split"] == "train" and point["epoch"] == 0 and point["step"] == i
                    and math.isfinite(point["loss"]), (folder, i))
            losses.append(point["loss"])
            if stairs:
                require(point["temperature"] == 1 - 0.99 * (i-1) / steps and point["lr"] == cfg["lr"],
                        (folder, i, "schedule"))
            if i == 1 or i % 100 == 0:
                sample = dict(step=i, loss=point["loss"])
                if stairs:
                    for k in DIAGNOSTICS:
                        require(math.isfinite(point[k]) and point[k] >= 0, (folder, i, k))
                        sample[k] = point[k]
                    require(max(point["transition_rate"], point["edge_rate"]) <= 1, (folder, i))
                    sample["temperature"] = point["temperature"]
                if i % 100 == 0:
                    sample["loss_100"] = fmean(losses)
                    losses.clear()
                row["curve"].append(sample)
        val = json.loads(stream.readline())
        require(not stream.read() and val["split"] == "validation" and val["step"] == steps
                and val["epoch"] == 0, folder)
    for k in ("peak_bytes", "optimizer_bytes", "units_per_s"):
        require(math.isfinite(val[k]) and val[k] > 0, (folder, k))
        row[k] = val[k]
    row["train_seconds_derived"] = not stairs
    elapsed = steps * (spec["length"] - 1) / val["units_per_s"]
    row["train_seconds"] = val["train_seconds"] if stairs else elapsed
    require(math.isclose(row["train_seconds"], elapsed), (folder, "time"))
    require((folder/"test.json").exists() != pilot, (folder, "test"))
    if stairs:
        require((folder/"best.pt").stat().st_size > 0, (folder, "checkpoint"))
    for split in (["val"] if pilot else ["val", "test"]):
        result = val if split == "val" else load(folder/"test.json")
        hard = result["score"]
        require(result["count"] == 65408 and math.isfinite(hard) and hard == result["loss"], folder)
        row[split] = hard
        if stairs:
            soft = result["soft_score"]
            require(math.isfinite(soft), folder)
            row[split+"_soft"] = soft
            row[split+"_gap"] = hard - soft
    return row


def stairs_runs(root):
    runs, excluded = {}, []
    for path in root.glob("*/run.json"):
        m = load(path)
        if m["status"] != "completed" or m["experiment"] not in ("EXP-Stairs", "EXP-Stairs-pilot"):
            excluded.append((path.parent.name, m["status"]))
            continue
        cfg = m["config"]
        key = m["experiment"], m["method"], m["bits"], m["seed"], cfg["alpha"], cfg["distance_power"]
        require(key not in runs, f"Duplicate {key}")
        runs[key] = path.parent

    def take(plan):
        spec, _, method, cfg, bits, seed = plan
        key = spec["id"], method, bits, seed, cfg["alpha"], cfg["distance_power"]
        require(key in runs, f"Missing {key}")
        return read(runs.pop(key), plan, STAIRS)

    pilots = [take(plan) for plan in matrix()]
    scores = {p: {} for p in PROFILES}
    for row in pilots:
        cfg = row["config"]
        scores[cfg["alpha"], cfg["distance_power"]][row["bits"]] = row["val"]
    winner = select(scores)
    selection = load(root/"selection.json")
    require(selection == dict(profile=list(winner), scores={str(p): {str(b): s for b,s in v.items()}
                                                          for p,v in scores.items()}), "selection.json")
    full = [take(plan) for plan in matrix(winner)]
    require(not runs, f"Unexpected runs: {list(runs)}")
    return pilots, full, selection, excluded


def controls(bl, qar):
    verify_bl(bl)
    plans = {(plan[2], plan[4], plan[5]): plan for plan in baseline()}
    rows = []
    for path in bl.glob("*/run.json"):
        m = load(path)
        rows.append(read(path.parent, plans[m["method"], m["bits"], m["seed"]], BL))
    return rows + qar_runs(qar)


def qar_runs(qar):
    rows = []
    spec = dict(baseline()[0][0], id="EXP-QAR", methods={"qar": {}})
    source = ROOT.parent/"BL"/"qar"
    cfg = load(source/"config.json")
    with (source/"results"/"runs.csv").open() as f:
        for ref in csv.DictReader(f):
            result, _ = read_run(qar, spec, cfg, ref["run"])
            require(result["test_score"] == float(ref["test_score"]), ref["run"])
            plan = spec, None, "qar", dict(cfg, lr=result["lr"]), int(ref["bits"]), int(ref["seed"])
            rows.append(read(qar/"artifacts"/ref["run"], plan, QAR))
    return rows


def summary(rows):
    result = []
    for bits in (2, 4):
        by_method = {}
        for name in ("boundary", "softstairs", "torchqat", "resqadam", "qar"):
            group = [r for r in rows if r["bits"] == bits and r["method"] == name]
            require(sorted(r["seed"] for r in group) == [0,1,2], (bits, name))
            by_method[name] = [r["test"] for r in sorted(group, key=lambda r: r["seed"])]
        for name, values in by_method.items():
            item = dict(bits=bits, method=name, n=3, mean=fmean(values), sd=stdev(values))
            if name != "boundary":
                delta = [a-b for a,b in zip(by_method["boundary"], values)]
                item.update(boundary_minus=delta, delta_mean=fmean(delta), delta_sd=stdev(delta))
            result.append(item)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--bl", type=Path, default=BASE)
    parser.add_argument("--qar", type=Path, default=Path("/workspace/SoftStairs-QAT/experiments/BL/qar"))
    args = parser.parse_args()
    pilots, full, selection, excluded = stairs_runs(args.artifacts)
    rows = full + controls(args.bl, args.qar)
    print(json.dumps(dict(selection=selection, pilots=pilots, excluded=excluded,
                          runs=rows, summary=summary(rows)), allow_nan=False, indent=2))
