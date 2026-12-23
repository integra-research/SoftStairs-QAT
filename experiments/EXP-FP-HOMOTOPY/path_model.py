"""Shared FP32 forward graph, BF16 cell lookup and train-time surrogate rules."""
import json
import numpy as np
import torch
from torch import nn
from fit_head import CKPT, backbone, digest

SITES = {"layer1": (0,), "layer2": (2,), "layer4": (6,), "joint": (0, 2, 6)}
STAGES = [f"layer{i}.{j}" for i in range(1, 5) for j in range(2)] + ["pool", "logits"]
PATHS = ("FP16-BF16", "FP32-BF16")
MODES = ("soft", "mid", "other", "hard")


def load_model(out):
    meta = json.loads((out / "run.json").read_text())
    assert digest(CKPT) == meta["sha256"]
    assert digest(out / "head.npz") == meta["head_sha256"]
    assert digest(out / "splits.json") == meta["split_sha256"]
    model = backbone()
    model.fc = nn.Linear(512, 101).cuda()
    with np.load(out / "head.npz") as f:
        model.fc.load_state_dict({k: torch.from_numpy(v) for k, v in f.items()})
    return model.eval(), json.loads((out / "splits.json").read_text())


def lookup(device):
    # For nonnegative FP32 the low 16 bits give the phase in a BF16 cell,
    # including subnormals. Evaluate in FP64, then round to the FP32 grid.
    u = torch.arange(65536, dtype=torch.float64) / 65536
    t = .01
    den = t * t + 4 * (1 - t) * torch.cos(torch.pi * u).square()
    deriv = t * (2 - t) / den
    soft = u + torch.atan2(-(1 - t) * torch.sin(2 * torch.pi * u),
                           t + 2 * (1 - t) * torch.cos(torch.pi * u).square()) / torch.pi
    soft[32768] = .5
    return (soft * 65536).round().int().to(device), deriv.float().to(device)


def quantize(x, path, table, mode, rule=None, trace=None):
    """mode=None packs four eval variants in the batch dimension."""
    z = x.detach()
    if path == "FP16-BF16":
        z = z.half().float()
    bits = z.contiguous().view(torch.int32)
    pos = bits & 65535
    ties = pos == 32768
    soft = ((bits - pos) + table[0][pos]).view(torch.float32)
    hard = z.bfloat16().float()
    if mode is None:
        s0, s1, s2, _ = soft.chunk(4)
        _, h1, h2, h3 = hard.chunk(4)
        _, m1, m2, _ = ties.chunk(4)
        return torch.cat([s0, torch.where(m1, h1, s1), torch.where(m2, s2, h2), h3])
    if mode == "mid":
        y = torch.where(ties, hard, soft)
    elif mode == "other":
        y = torch.where(ties, soft, hard)
    else:
        y = soft if mode == "soft" else hard
    if rule is not None:
        x.retain_grad()
        gate = table[1][pos] if rule == "stairs" else 1.
        y = y + (x - x.detach()) * gate
        y.retain_grad()
        trace.append((x, y, ties))
    return y


def blocks(model):
    return [b for i in range(1, 5) for b in getattr(model, f"layer{i}")]


def stem(model, x):
    return model.maxpool(model.relu(model.bn1(model.conv1(x))))


def step(block, x, path, table, mode=None, rule=None, trace=None):
    skip = x if block.downsample is None else block.downsample(x)
    a = block.relu(block.bn1(block.conv1(x)))
    a = quantize(a, path, table, mode, rule, trace)
    return block.relu(block.bn2(block.conv2(a)) + skip)


def train_forward(model, x, where, path, table, mode, rule):
    trace = []
    a = stem(model, x)
    for i, block in enumerate(blocks(model)):
        a = step(block, a, path, table, mode, rule, trace) if i in where else block(a)
    return model.fc(model.avgpool(a).flatten(1)), trace
