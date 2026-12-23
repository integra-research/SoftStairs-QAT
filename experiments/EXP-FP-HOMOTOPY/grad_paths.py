"""Train-mode diagnostic on 10 fixed Food-101 batches, no optimizer updates.
Run .venv/bin/python experiments/EXP-FP-HOMOTOPY/grad_paths.py RUN_ID after eval_paths.py.
Restore BN buffers per trial. Save paired backbone gradients, norms, cosines,
tie energy and losses under SoftStairs and STE to gradients.json.
"""
import json
import shutil
import sys
import traceback
from fit_head import HERE, batches, now, save, setup
from path_model import PATHS, MODES, SITES, load_model, lookup, train_forward
import torch
from torch.nn.functional import cross_entropy


def compare(x, ref):
    """Norm of x relative to ref, and direction similarity."""
    nx, nr = x.norm(), ref.norm()
    cos = x.dot(ref) / (nx * nr)
    return dict(norm=nx.item(), reference=nr.item(), ratio=(nx / nr).item() if nr else None,
                cosine=cos.item() if nx and nr else None)


def fraction(grad, ties):
    sq = grad.square()
    total = sq.sum()
    return float((sq * ties).sum() / total) if total else None


def measure(model, buffers, x, y, table, where=(), path="", mode="soft", rule="ste"):
    with torch.no_grad():
        for buf, state in buffers:
            buf.copy_(state)
    model.zero_grad(set_to_none=True)
    logits, trace = train_forward(model, x, where, path, table, mode, rule)
    loss = cross_entropy(logits, y)
    loss.backward()
    weights = torch.cat([p.grad.detach().flatten() for p in model.parameters() if p.requires_grad]).double()
    if not weights.isfinite().all() or not loss.isfinite():
        raise ValueError("Nonfinite gradient/loss")
    acts = {}
    for site, (a, q, mask) in zip(where, trace):
        if rule == "ste":
            torch.testing.assert_close(a.grad, q.grad, rtol=0, atol=0)
        acts[str(site)] = dict(ties=int(mask.sum()), n=mask.numel(),
                               before_gate=fraction(q.grad, mask), after_gate=fraction(a.grad, mask),
                               incoming_norm=q.grad.norm().item(), outgoing_norm=a.grad.norm().item())
    return weights, logits.detach(), dict(loss=loss.item(), activations=acts)


def diagnose(out, meta):
    model, data = load_model(out)
    model.train()
    model.fc.requires_grad_(False)
    buffers = [(b, b.clone()) for b in model.buffers()]
    table = lookup("cuda")
    records = []
    for i, (x, y) in enumerate(batches(data, "grad", 32)):
        assert len(y) == 32
        args = model, buffers, x.cuda(), y.cuda(), table
        base, _, ref = measure(*args)
        batch = dict(index=i, fp32_loss=ref["loss"], fp32_norm=base.norm().item(), paths={})
        for path in PATHS:
            for site, where in SITES.items():
                key = path + "/" + site
                trials, soft = {}, {}
                for mode in MODES:
                    current = {}
                    trial = {}
                    for rule in ("stairs", "ste"):
                        grad, logits, stats = measure(*args, where, path, mode, rule)
                        if rule == "stairs":
                            first = logits
                        else:
                            torch.testing.assert_close(logits, first, rtol=0, atol=0)
                        current[rule] = grad
                        if mode == "soft":
                            soft[rule] = grad
                        stats["vs_fp32"] = compare(grad, base)
                        stats["vs_soft"] = compare(grad, soft[rule])
                        trial[rule] = stats
                    trial["stairs_vs_ste"] = compare(current["stairs"], current["ste"])
                    trials[mode] = trial
                batch["paths"][key] = trials
        records.append(batch)
        save(out / "gradients.json", records)
        print(now(), "gradient batch", i + 1, flush=True)
    assert len(records) == 10
    meta.update(status="completed", grad_end=now(), equal_logits=True)


def main():
    setup()
    out = HERE / "artifacts" / sys.argv[1]
    meta = json.loads((out / "run.json").read_text())
    assert meta["status"] in ("evaluated", "grad_failed")
    for f in ("grad_paths.py", "test_paths.py"):
        shutil.copyfile(HERE / f, out / (f + ".txt"))
    meta.update(status="gradients", grad_start=now(), train_batches=10, train_batch_size=32,
                criterion="mean cross entropy", bn_reset=True, optimizer_steps_backbone=0)
    save(out / "run.json", meta)
    try:
        diagnose(out, meta)
    except BaseException:
        meta.update(status="grad_failed", grad_error=traceback.format_exc())
        raise
    finally:
        save(out / "run.json", meta)


if __name__ == "__main__":
    main()
