"""EXP-FP-HOMOTOPY: run .venv/bin/python experiments/EXP-FP-HOMOTOPY/run.py.

Probe all six directions between FP32, FP16 and BF16 on format boundaries,
ResNet-18 weights and inputs to three convolutions (101 Food-101 images).
Compare local SoftStairs to hard PyTorch rounding. Save phase histograms,
TV, derivative moments, soft-to-hard gaps, rounding errors by temperature and exponent, figures, sample identities,
full-map convolution RMS changes, channel/exponent histograms, equal-size TV and RMS through BN, shortcut addition and ReLU, configuration and checks in artifacts/<UTC run ID>/. No training or downloads.
"""
import importlib.util
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import torch
import torchvision
from PIL import Image
from layer_study import LayerStudy
from block_study import SIZE, REPEATS, STAGES, MASKS
import numpy as np
from torchvision.models import ResNet18_Weights, resnet18

matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# Load the standalone forward map without importing the training stack.
_spec = importlib.util.spec_from_file_location("soft_stairs", ROOT / "softstairs_qat/core/soft_stairs.py")
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
SoftStairs = _module.SoftStairs

TYPES = {"FP16": torch.float16, "BF16": torch.bfloat16}
TEMPS = [1., .75, .5, .25, .1, .01, 0.]
LAYERS = ["layer1.0.conv2", "layer2.0.conv2", "layer4.0.conv2"]
LIMIT = 4096
BINS = 16
THRESHOLD = .05


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


@lru_cache
def nodes(name):
    codes = torch.arange(-32768, 32768, dtype=torch.int16)
    values = codes.view(TYPES[name])
    finite = values[values.isfinite()]
    check(torch.equal(finite.float().to(values.dtype).view(torch.int16),
                      finite.view(torch.int16)), "FP32 expansion")
    return finite.double().sort().values


@lru_cache
def lattice(name):
    return nodes(name).unique_consecutive()


def probes(name):
    grid = lattice(name)
    mid = ((grid[1:] + grid[:-1]) / 2).float()
    limit = (grid[-1] + (grid[-1] - grid[-2]) / 2).float()
    mid = torch.cat((mid, limit.view(1), -limit.view(1)))
    inf = torch.full_like(mid, torch.inf)
    max32 = torch.finfo(torch.float32).max
    return torch.cat((grid.float(), mid, mid.nextafter(inf), mid.nextafter(-inf),
                      torch.tensor([max32, -max32]))).unique().double()


def locate(x, target):
    """Return local coordinates and independent round-to-nearest-even."""
    grid = lattice(target)
    index = torch.searchsorted(grid, x, right=True).clamp(1, len(grid) - 1)
    left, right = grid[index - 1], grid[index]
    width = right - left
    u = (x - left) / width
    # Zero has even parity. Adjacent finite nodes alternate on both sides.
    left_odd = (index - 1 - len(grid) // 2) % 2 == 1
    hard = torch.where((u > .5) | ((u == .5) & left_odd), right, left)
    u[x == grid[-1]] = 0
    return u, width, hard


def smooth(x, u, width, t):
    if t == 1:
        return x
    shift = SoftStairs(t=t).forward(u) - u
    shift[u == .5] = 0
    check(shift.abs().max() <= .5 + 1e-12, "half-step bound")
    return x + width * shift


def mean(x):
    return x.mean().item() if x.numel() else None


def analyze(raw, src, dst, by_order=False):
    dtype = TYPES.get(src, torch.float32)
    source = raw.to(dtype)
    valid = source.isfinite()
    x = source[valid].double()
    original = raw[valid].double()
    q = source[valid].to(TYPES.get(dst, torch.float32)).double()
    if dst == "FP32":
        # Every finite 16-bit input is a node. No dense FP32 lattice needed.
        check(torch.equal(q.to(dtype).view(torch.int16), source[valid].view(torch.int16)),
              "lossy expansion")
        inside = torch.ones_like(x, dtype=torch.bool)
        z = x
        u = torch.zeros_like(z)
        width = torch.nextafter(z.float(), torch.full_like(z, torch.inf).float()).double() - z
    else:
        grid = lattice(dst)
        inside = x.abs() <= grid[-1]
        z = x[inside]
        u, width, hard = locate(z, dst)
        check(torch.equal(hard, q[inside]), f"rounding mismatch {src} -> {dst}")
        cutoff = grid[-1] + (grid[-1] - grid[-2]) / 2
        check(torch.equal(q.isinf(), x.abs() >= cutoff), "overflow cutoff")
        check((q[~inside & q.isfinite()].abs() == grid[-1]).all(), "outside rounding")
    phase = u[z != 0]
    hist = torch.bincount((phase * BINS).long(), minlength=BINS)
    tv = ((hist.double() / len(phase) - 1 / BINS).abs().sum() / 2).item() if len(phase) else None
    stats = dict(
        n=len(raw), first_mae=mean(
            (x - original).abs()), first_overflow=int(
            (~valid).sum()), zeros=int(
                (x == 0).sum()), outside=int(
                    (~inside).sum()), overflow=int(
                        q.isinf().sum()), lost=int(
                            ((x != 0) & (
                                q == 0)).sum()), nonzero_inside=len(phase), nodes=int(
                                    (phase == 0).sum()), ties=int(
                                        (phase == .5).sum()), hist=hist.tolist(), tv=tv, temperatures=[])
    if by_order:
        exponent = torch.frexp(x.abs())[1] - 1
        stats["orders"] = []
    for t in TEMPS:
        if t:
            y = smooth(z, u, width, t)
            derivative = SoftStairs(t=t, normalized=False).derivative(u)
            keep = inside
        else:
            keep = q.isfinite()
            y = q[keep]
        err = y - x[keep]
        if dst == "FP32":
            check(torch.equal(y, x), "nonzero expansion error")
            check(torch.equal(y - original, x - original), "first error changed")
        stats["temperatures"].append(
            dict(
                t=t,
                n=len(y),
                mae=mean(
                    err.abs()),
                gap=mean(
                    (y - q[keep]).abs()),
                m1=mean(derivative) if t else None,
                m2=mean(
                    derivative.square()) if t else None,
                bias=mean(err),
                maximum=err.abs().max().item() if len(y) else None,
                changed=mean(
                    (err != 0).double()),
                total_mae=mean(
                    (y - original[keep]).abs())))
        if by_order:
            nonzero = x[keep] != 0
            k = exponent[keep][nonzero].long() + 149
            count = torch.bincount(k, minlength=277)
            sums = torch.bincount(k, weights=err[nonzero].abs(), minlength=277)
            changed = torch.bincount(k[err[nonzero] != 0], minlength=277)
            for i in count.nonzero().flatten().tolist():
                stats["orders"].append(dict(t=t, k=i - 149, n=int(count[i]),
                                            changed=int(changed[i]), mae=float(sums[i] / count[i])))
    return stats


def collect(out, meta):
    weights = ResNet18_Weights.IMAGENET1K_V1
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    meta.update(weights=str(weights), checkpoint=str(path), sha256=digest(path),
                preprocessing=str(weights.transforms()))
    check(meta["sha256"].startswith("f37072fd"), "unexpected weights")
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    transform = weights.transforms()
    food = ROOT / "data/food-101"
    selection = {}
    for item in (food / "meta/test.txt").read_text().splitlines():
        selection.setdefault(item.split("/")[0], item)
    check(len(selection) == 101, "class count")
    inputs = {layer: [] for layer in LAYERS}
    generator = torch.Generator().manual_seed(0)

    study = LayerStudy(locate, smooth, TYPES, BINS)
    meta.update(full_maps=True, layer_paths=study.paths, stages=STAGES, masks=MASKS,
                soft_temperature=.01, channel_size=SIZE, channel_seeds=list(range(REPEATS)),
                numpy=np.__version__, control="uniform multinomial")
    # Use the actual shortcut output for projected residuals.
    pending = {}

    def on_block(name):
        def hook(block, args, output):
            skip = args[0] if block.downsample is None else pending.pop(name + ".skip")
            study.update(name, block.conv2, pending.pop(name), block, skip)
        return hook

    def on_skip(name):
        def hook(module, args, output):
            pending[name + ".skip"] = output
        return hook

    def capture(name):
        def hook(module, args):
            pending[name] = args[0]
            flat = args[0].flatten()
            idx = torch.randperm(flat.numel(), generator=generator)[:LIMIT]
            inputs[name].append(flat[idx])
        return hook

    arrays = {}
    for name in LAYERS:
        module = model.get_submodule(name)
        arrays["weight/" + name] = module.weight.detach().flatten()
        module.register_forward_pre_hook(capture(name))
        block = model.get_submodule(name.rsplit(".", 1)[0])
        if block.downsample is not None:
            block.downsample.register_forward_hook(on_skip(name))
        block.register_forward_hook(on_block(name))
    images = []
    for item in selection.values():
        path = food / "images" / (item + ".jpg")
        with Image.open(path) as image:
            model(transform(image.convert("RGB")).unsqueeze(0))
        images.append(dict(image=item, sha256=digest(path)))
        if len(images) % 25 == 0:
            print("Full maps", len(images), flush=True)
    save(out / "images.json", images)
    for name, samples in inputs.items():
        check(len(samples) == 101, name)
        arrays["activation/" + name] = torch.cat(samples)
    study.finish(out, save)
    return arrays


def fp32_checks(results, out):
    checks = {}
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharex=True)
    for col, name in enumerate(LAYERS):
        group = results["activation/" + name]
        values = {}
        for pair in ["FP32-BF16", "FP16-BF16"]:
            d = group[pair]
            rows = [r for r in d["temperatures"] if r["t"] > 0]
            r = next(r for r in rows if r["t"] == .01)
            values[pair] = dict(tie_rate=d["ties"] / d["nonzero_inside"], gap=r["gap"], m2=r["m2"])
            for ax, metric in zip(axes[:, col], ["gap", "m2"]):
                ax.loglog([v["t"] for v in rows], [v[metric] for v in rows], ".-", label=pair)
                ax.grid(alpha=.25)
        axes[0, col].set_title(name)
        axes[1, col].set_xlabel("Температура")
        direct, via = values.values()
        values["lower"] = {key: direct[key] < via[key] for key in direct}
        checks[name] = values
    axes[0, 0].set_ylabel("MAE до жёсткого выхода")
    axes[1, 0].set_ylabel("Второй момент производной")
    axes[0, 0].invert_xaxis()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.savefig(out / "fp32.svg")
    plt.close(fig)
    save(out / "fp32.json", checks)
    return all(all(row["lower"].values()) for row in checks.values())


def figures(out, results, line):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), layout="constrained")
    colors = ["#006e73", "#ca5500", "#5446a5"]
    for row, kind in enumerate(["activation", "weight"]):
        for ax, dst in zip(axes[row], TYPES):
            for layer, color in zip(LAYERS, colors):
                data = results[kind + "/" + layer]["FP32-" + dst]
                ax.plot(range(BINS), [100 * v / data["nonzero_inside"] for v in data["hist"]],
                        ".-", color=color, label=layer)
            ax.axhline(100 / BINS, color="grey", ls="--", lw=1)
            ax.set(title=("Активации" if row == 0 else "Веса") + " · " + dst,
                   xlabel="Номер участка ячейки", ylabel="Доля, %", xticks=range(0, BINS, 2))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), fontsize=9, ncol=3, loc="outside lower center")
    fig.savefig(out / "phase.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for pair, data in line.items():
        rows = [r for r in data["orders"] if r["t"] == 0 and -26 <= r["k"] <= 16]
        axes[0].plot([r["k"] for r in rows], [r["changed"] / r["n"] for r in rows],
                     ".-", label=pair)
        steps = results["activation/" + LAYERS[0]][pair]["temperatures"]
        axes[1].plot([r["t"] for r in steps], [r["mae"] for r in steps], ".-", label=pair)
    axes[0].set(xlabel="Двоичный порядок", ylabel="Доля изменённых значений",
                title="Жёсткое округление · конечные пары")
    axes[1].set(xlabel="Температура", ylabel="MAE", title="Активации " + LAYERS[0])
    axes[1].invert_xaxis()
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(out / "errors.svg")
    plt.close(fig)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_flush_denormal(False)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = HERE / "artifacts" / run_id
    out.mkdir(parents=True)
    print(out, flush=True)
    meta = dict(id=run_id, status="running", python=sys.version, torch=torch.__version__,
                torchvision=torchvision.__version__, matplotlib=matplotlib.__version__,
                platform=platform.platform(), device="cpu", threads=2, seed=0, repeats=1,
                layers=LAYERS, limit=LIMIT, bins=BINS, threshold=THRESHOLD, temperatures=TEMPS,
                command=".venv/bin/python experiments/EXP-FP-HOMOTOPY/run.py")
    save(out / "run.json", meta)
    try:
        for path in [
                Path(__file__),
                HERE / "layer_study.py",
                HERE / "block_study.py",
                HERE / "protocol.md",
                HERE / "test_fp.py",
                ROOT / "softstairs_qat/core/soft_stairs.py"]:
            shutil.copyfile(path, out / (path.name + ".txt"))
        for key, args in [("revision", ["rev-parse", "HEAD"]), ("changes", ["status", "--short"])]:
            meta[key] = subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
        meta["protocol_sha256"] = digest(HERE / "protocol.md")
        line = {}
        pairs = [(src, dst) for dst in ["FP32", *TYPES] for src in ["FP32", *TYPES] if src != dst]
        meta.update(pairs=pairs, h2_temperature=.01, normalized=False, async_t_factor=1)
        for src, dst in pairs:
            raw = probes(dst) if src == "FP32" else nodes(src)
            line[src + "-" + dst] = analyze(raw, src, dst, True)
        save(out / "line.json", line)
        print("Boundary checks passed", flush=True)
        results = {}
        for key, raw in collect(out, meta).items():
            check(raw.isfinite().all(), key)
            results[key] = {s + "-" + d: analyze(raw, s, d) for s, d in pairs}
            print(key, len(raw), flush=True)
        save(out / "metrics.json", results)
        tv = [results["activation/" + name]["FP32-" + dst]["tv"] for name in LAYERS for dst in TYPES]
        check(len(results) == 6 and all(v is not None for v in tv), "coverage")
        check(len(line) == 6 and all(len(g) == 6 for g in results.values()), "pairs")
        figures(out, results, line)
        meta["h2_supported"] = fp32_checks(results, out)
        meta.update(status="completed", max_tv=max(tv), reached=sum(v >= THRESHOLD for v in tv),
                    groups=len(tv), boundary_checks="passed")
    except BaseException:
        meta.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        meta["end"] = datetime.now(timezone.utc).isoformat()
        save(out / "run.json", meta)


if __name__ == "__main__":
    main()
