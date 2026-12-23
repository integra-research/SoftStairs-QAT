"""Evaluate Food-101 top-1, prediction flips and downstream RMS.
Run .venv/bin/python experiments/EXP-FP-HOMOTOPY/eval_paths.py RUN_ID after fit_head.py.
For each source and intervention set, four variants share the FP32 prefix.
Save exact test predictions, paired outcomes, stage RMS and progress in the run.
"""
import json
import shutil
import sys
import traceback
from collections import defaultdict

from fit_head import HERE, batches, now, save, setup
from path_model import PATHS, MODES, SITES, STAGES, blocks, load_model, lookup, stem, step
import numpy as np
import torch


def paired(pred, base, y):
    hit, ref = pred == y, base == y
    return dict(correct=int(hit.sum()), top1=float(hit.mean()),
                flips=int((pred != base).sum()), gains=int((hit & ~ref).sum()),
                losses=int((~hit & ref).sum()))


@torch.inference_mode()
def evaluate(out, meta):
    model, data = load_model(out)
    table = lookup("cuda")
    parts = blocks(model)
    sums, counts = {}, {}
    preds = defaultdict(list)
    for it, (x, y) in enumerate(batches(data, "test", 48)):
        n = len(y)
        x = x.cuda()
        prefix = [stem(model, x)]
        for block in parts:
            prefix.append(block(prefix[-1]))
        base = model.fc(model.avgpool(prefix[-1]).flatten(1))
        if not it:
            torch.testing.assert_close(base, model(x), atol=0, rtol=0)
        preds["target"].append(y)
        preds["FP32"].append(base.argmax(1).cpu())
        for path in PATHS:
            for site, where in SITES.items():
                key = path + "/" + site
                a = prefix[where[0]].repeat(4, 1, 1, 1)
                for i in range(where[0], len(parts) + 2):
                    if i < len(parts):
                        a = step(parts[i], a, path, table) if i in where else parts[i](a)
                    elif i == len(parts):
                        a = model.avgpool(a).flatten(1)
                    else:
                        a = model.fc(a)
                    stage = (key, STAGES[i])
                    packed = a.reshape(4, n, -1)
                    sq = (packed[1:] - packed[:1]).square().sum((1, 2))
                    sums[stage] = sums.get(stage, 0) + sq.double()
                    counts[stage] = counts.get(stage, 0) + packed[0].numel()
                preds[key].append(a.argmax(1).reshape(4, n))
        if it % 40 == 0:
            print(now(), "test", (it + 1) * 48, flush=True)
    preds = {k: torch.cat(v, -1).cpu().numpy() for k, v in preds.items()}
    y = preds["target"]
    assert len(y) == 25250 and np.all(np.bincount(y) == 250)
    np.savez_compressed(out / "predictions.npz", **preds)
    results = {"FP32": paired(preds["FP32"], preds["FP32"], y)}
    for key, values in preds.items():
        if key in ("target", "FP32"):
            continue
        scores = {m: paired(p, values[0], y) for m, p in zip(MODES, values)}
        rms = {}
        for (k, name), ss in sums.items():
            if k != key:
                continue
            v = (ss / counts[(k, name)]).sqrt()
            assert v.isfinite().all()
            rms[name] = dict(zip(MODES[1:], v.tolist()))
        results[key] = dict(scores=scores, rms=rms,
                            hard_vs_fp32=paired(values[3], preds["FP32"], y))
    save(out / "evaluation.json", results)
    print("FP32 top-1", results["FP32"], flush=True)
    meta.update(status="evaluated", eval_end=now())


def main():
    setup()
    out = HERE / "artifacts" / sys.argv[1]
    meta = json.loads((out / "run.json").read_text())
    assert meta["status"] in ("head_ready", "eval_failed")
    for f in ["path_model.py", "eval_paths.py"]:
        shutil.copyfile(HERE / f, out / (f + ".txt"))
    meta.update(status="evaluating", eval_start=now(), test_n=25250, batch=48,
                paths=PATHS, modes=MODES, sites=SITES, stages=STAGES, temperature=.01)
    save(out / "run.json", meta)
    try:
        evaluate(out, meta)
    except BaseException:
        meta.update(status="eval_failed", eval_error=traceback.format_exc())
        raise
    finally:
        save(out / "run.json", meta)


if __name__ == "__main__":
    main()
