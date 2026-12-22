"""Food-101 SoftStairs and DSQ comparison based on PR 11, isolated from reg1."""
import argparse
import math
import random
import tempfile
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from run import DSQQuantizer, SoftStairsQuantizer
from experiments.BL import protocol as bl
from experiments.BL.weight_stats import weight_snapshot


def split_indices(labels):
    from sklearn.model_selection import train_test_split
    y = np.asarray(labels)
    train, val = train_test_split(np.arange(len(y)), train_size=0.6,
                                  stratify=y, random_state=42)
    probe, _ = train_test_split(train, train_size=5050, stratify=y[train], random_state=42)
    assert (len(train), len(val), len(probe)) == (45450, 30300, 5050)
    assert not set(train).intersection(val) and set(probe).issubset(train)
    assert (np.bincount(y[probe]) == 50).all()
    return train.tolist(), val.tolist(), probe.tolist()


def loaders(smoke):
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
                                   transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    eval_tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                                  transforms.ToTensor(), norm])
    if smoke:
        source = datasets.FakeData(12, (3, 32, 32), 101, transform=train_tf)
        clean = datasets.FakeData(12, (3, 32, 32), 101, transform=eval_tf)
        tr, va, probe = list(range(10)), [10, 11], [0, 1]
    else:
        source = datasets.Food101(bl.ROOT / "data", split="train", transform=train_tf)
        clean = datasets.Food101(bl.ROOT / "data", split="train", transform=eval_tf)
        tr, va, probe = split_indices(source._labels)

    def loader(ds, ids, shuffle=False):
        return DataLoader(Subset(ds, ids), batch_size=2 if smoke else 16, shuffle=shuffle,
                          num_workers=0 if smoke else 4, generator=torch.Generator().manual_seed(42))

    return loader(source, tr, True), loader(clean, va), loader(clean, probe), dict(
        train_indices=tr, validation_indices=va, probe_indices=probe)


def train_epoch(model, q, train, opt, epoch, out):
    q.activate_hooks()
    model.train()
    correct = seen = 0
    loss_sum = 0.
    opt.zero_grad(set_to_none=True)
    for i, (x, y) in enumerate(train, 1):
        x, y = x.cuda(), y.cuda()
        if (i - 1) % 4 == 0:
            group_size = min(4 * train.batch_size, len(train.dataset) - seen)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
        (loss / group_size).backward()
        if i % 4 == 0 or i == len(train):
            opt.step()
            opt.zero_grad(set_to_none=True)
            q.step()
        hits = int((logits.argmax(1) == y).sum())
        value = loss.item()
        if not math.isfinite(value):
            raise FloatingPointError((epoch, i))
        seen += len(y)
        correct += hits
        loss_sum += value
        bl.append_metric(out / "batch_metrics.jsonl", dict(
            epoch=epoch, batch=i, step=q.current_step, loss=value / len(y),
            accuracy=100 * hits / len(y), scheduled_temperature=q.get_current_t()))
    return loss_sum / seen, 100 * correct / seen


def run_one(bits, alpha, root, smoke):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    epochs = 1 if smoke else 15
    train, val, probe, split = loaders(smoke)
    steps = math.ceil(len(train) / 4)
    cfg = bl.QuantizationConfig(
        type="standard", n_bits=bits, symmetric=False, per_row=True, normalized=True,
        moving_average=True, recalc_scale_each_step=False, clamp_codes=True,
        code_warp=False, async_t_factor=1., t_scheduler_strategy="exp", t_start=0.4,
        t_end=0.05, t_tau=8., early_power=0.95, min_majorant=0., n_steps=epochs * steps)
    variant = "softstairs" if alpha is None else f"dsq-alpha-{alpha:g}"
    out = root / f"pr11-ema15-{variant}-b{bits}-seed42-{uuid4().hex[:8]}"
    if not smoke:
        for prior in root.glob(f"pr11-ema15-{variant}-b{bits}-seed42-*/run.json"):
            import json
            if json.loads(prior.read_text())["status"] == "completed":
                print("Already completed", prior.parent, flush=True)
                return
    out.mkdir(parents=True)
    meta = dict(protocol="pr11-ema15", status="running", variant=variant, alpha=alpha,
                bits=bits, seed=42, split_seed=42, epochs=epochs, smoke=smoke,
                model=bl.DEIT_MODEL, pretrained=None if smoke else bl.DEIT_WEIGHTS,
                optimizer="SGD", lr=0.01, momentum=0., weight_decay=0., precision="bf16",
                batch_size=train.batch_size, accumulate=4, quantizer=vars(cfg))
    bl.write_json(out / "run.json", meta)
    bl.write_json(out / "split.json", split)
    try:
        model = bl.make_deit(bl.ROOT / "data", pretrained=not smoke).cuda()
        excluded = {n for n, m in model.named_modules() if not isinstance(m, (nn.Linear, nn.Conv2d))}
        if alpha is None:
            q = SoftStairsQuantizer(model, cfg, excluded_modules=excluded)
        else:
            q = DSQQuantizer(model, cfg, alpha=alpha, excluded_modules=excluded)
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0., weight_decay=0.)
        for epoch in range(1, epochs + 1):
            loss, acc = train_epoch(model, q, train, opt, epoch, out)
            assert q.current_step == steps * epoch
            with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
                scores = bl.evaluate_quantization(model, q, val, "cuda", lambda mode: None)
                # evaluate_quantization leaves the hard weights active.
                hard_acc, hard_loss = bl.evaluate(model, probe, "cuda")
            row = dict(epoch=epoch, train_loss=loss, train_accuracy=acc,
                       hard_train_accuracy=hard_acc, hard_train_loss=hard_loss,
                       accuracy_ss=scores["accuracy_ss"], validation_loss_ss=scores["loss_ss"],
                       validation_loss_fake_quant=scores["loss_fake_quant"],
                       accuracy_fake_quant=scores["accuracy_fake_quant"],
                       hard_gap_pp=hard_acc - scores["accuracy_fake_quant"],
                       effective_temperature=float(q.t), **q.estimate_quantization_errors())
            if not all(math.isfinite(v) for v in row.values()):
                raise FloatingPointError(row)
            stats = weight_snapshot(q, epoch)
            counts = stats["overall"]["fake_quant_counts"]
            assert len(counts) == 2**bits and sum(counts) == stats["overall"]["count"]
            bl.append_metric(out / "weight_stats.jsonl", stats)
            bl.append_metric(out / "metrics.jsonl", row)
            print(out.name, epoch, row["accuracy_fake_quant"], flush=True)
        bl.write_json(out / "endpoint.json", row)
        meta["status"] = "completed"
    except BaseException as exc:
        meta.update(status="failed", error=repr(exc))
        raise
    finally:
        bl.write_json(out / "run.json", meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bits", type=int, nargs="+", choices=(2, 4), default=[2])
    parser.add_argument("--alpha", type=float, nargs="+", help="DSQ values after the baseline")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("CUDA with BF16 required")
    if any(not math.isfinite(a) or a < 0 for a in args.alpha or []):
        parser.error("alpha must be finite and nonnegative")
    if not args.smoke:
        import fcntl
        artifacts = Path(__file__).resolve().parent / "artifacts"
        artifacts.mkdir(exist_ok=True)
        lock = (artifacts / "pr11-ema15.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) if args.smoke else Path(__file__).resolve().parent / "artifacts"
        for bits in dict.fromkeys(args.bits):
            for alpha in [None, *dict.fromkeys(args.alpha or [])]:
                run_one(bits, alpha, root, args.smoke)
