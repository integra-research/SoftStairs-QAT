"""Check published BL tables or export them from explicitly selected runs. CPU, stdlib only."""
import argparse
import csv
import io
import itertools
import json
import math
import re
from pathlib import Path
from statistics import fmean

BASE = Path(__file__).resolve().parent


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(rows):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def read_run(folder, spec, cfg, name, method=None):
    require(Path(name).name == name and name not in ("", ".."), name)
    root = folder / "artifacts" / name
    meta = json.loads((root / "run.json").read_text())
    bits, seed = meta["bits"], meta["seed"]
    settings = dict(cfg)
    if isinstance(settings["lr"], dict):
        settings["lr"] = settings["lr"][str(bits)]
    require(name in (meta["run_id"], meta["run_id"].removeprefix("EXP-")) and
            meta["method"] == (method or folder.name) and meta["status"] == "completed" and
            meta["hypothesis"] == spec and meta["config"] == settings,
            f"{name}: wrong run, status or setup")
    losses, rates, curve, validation = [], [], [], []
    step = 0
    with (root / "metrics.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            train = row["split"] == "train"
            step += int(train)
            require(row["step"] == step and math.isfinite(row["loss"]) and
                    row["epoch"] == len(validation), f"{name}: invalid step {step}")
            if train:
                losses.append(row["loss"])
                if "transition_rate" in row:
                    rates.append(row["transition_rate"])
                if "steps" not in spec or len(losses) < 100:
                    continue
            else:
                require(row["split"] == "validation" and math.isfinite(row["score"]), name)
                validation.append(row)
            if losses:
                point = dict(run=name, epoch=row["epoch"] + 1, first_step=step-len(losses)+1,
                             last_step=step, train_loss=fmean(losses), val_score="")
                if rates:
                    point["transition_rate"] = fmean(rates)
                curve.append(point)
                losses.clear()
                rates.clear()
            if not train:
                curve[-1]["val_score"] = row["score"]
    require(step == meta["steps"] == spec.get("steps", step) and
            len(validation) == spec["epochs"] and validation[-1]["step"] == step,
            f"{name}: incomplete metrics")
    choose = max if spec["direction"] == "max" else min
    best = choose(validation, key=lambda x: x["score"])
    test = json.loads((root / "test.json").read_text())
    require(best["epoch"] == meta["best_epoch"] and test["count"] > 0 and
            all(math.isfinite(test[k]) for k in ("loss", "score")), name)
    result = dict(run=name, bits=bits, seed=seed, steps=step, lr=settings["lr"],
                  best_epoch=best["epoch"] + 1, metric=spec["metric"],
                  val_score=best["score"], test_score=test["score"], test_loss=test["loss"],
                  test_count=int(test["count"]), peak_bytes=max(v["peak_bytes"] for v in validation),
                  optimizer_bytes=best["optimizer_bytes"], commit=meta["commit"])
    return result, curve


def collect(folder, names, method=None):
    method = method or folder.name
    text = (folder / "hypothesis.md").read_text()
    block, = re.findall(r"^`{3}baseline-json\s*\n(.*?)^`{3}", text, re.M | re.S)
    spec = json.loads(block)
    cfg = json.loads((BASE / method / "config.json").read_text())
    cfg.update(spec["methods"][method])
    runs, points = [], []
    for name in names:
        run, series = read_run(folder, spec, cfg, name, method)
        runs.append(run)
        points.extend(series)
    expected = list(itertools.product(spec["bits"], spec["seeds"]))
    require([(r["bits"], r["seed"]) for r in runs] == expected, "Check bits, seeds and order")
    return {"runs.csv": table(runs), "curves.csv": table(points)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=("qar", "resqadam", "torchqat", "trs"))
    parser.add_argument("--export", type=Path, help="New directory for an independent copy")
    parser.add_argument("--runs", nargs="+", help="Artifact directories in hypothesis order")
    parser.add_argument("--experiment", type=Path, help="External EXP directory with hypothesis and artifacts")
    args = parser.parse_args()
    folder = args.experiment or BASE / args.method
    published = folder / "results"
    if args.experiment:
        published = published / args.method
    if args.runs and not args.export:
        parser.error("--runs requires --export")
    names = args.runs or [r["run"] for r in csv.DictReader((published / "runs.csv").read_text().splitlines())]
    files = collect(folder, names, args.method)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for key, content in files.items():
            (args.export / key).write_text(content)
    else:
        for key, content in files.items():
            require(content == (published / key).read_text(), f"Mismatch: {key}")
    print(f"{args.method}: {len(names)} runs OK")


if __name__ == "__main__":
    main()
