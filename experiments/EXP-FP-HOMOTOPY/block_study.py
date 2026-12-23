"""Equal-size channel samples and local perturbations through ResNet BasicBlock."""
from collections import defaultdict
from math import sqrt

import numpy as np
import torch
import torch.nn.functional as F

SIZE = 126
REPEATS = 100
STAGES = ("conv", "bn", "add", "relu")
MASKS = ("all", "mid", "other")


def equal_samples(hist, size=SIZE, repeats=REPEATS):
    """Sample each histogram without replacement; independent uniform reference."""
    if hist.min() < 0 or hist.sum(1).min() < size:
        raise ValueError("Insufficient channel population")
    channels, bins = hist.shape
    prob = np.full(bins, 1 / bins)
    tv = np.empty((repeats, 2, channels))
    for seed in range(repeats):
        rng = np.random.default_rng(seed)
        sampled = np.stack([rng.multivariate_hypergeometric(row, size) for row in hist])
        control = rng.multinomial(size, prob, size=channels)
        tv[seed] = np.abs(np.stack([sampled, control]) / size - prob).sum(-1) / 2
    return tv


def channel_summary(groups, out):
    result, arrays = {}, {}
    for key, group in groups.items():
        hist = np.array([c["hist"] for c in group["channels"]], dtype=np.int64)
        tv = equal_samples(hist)
        arrays[key.replace("/", "_")] = tv
        result[key] = dict(channels=len(hist), minimum=int(hist.sum(1).min()))
        for i, label in enumerate(["observed", "uniform"]):
            medians = np.median(tv[:, i, :], axis=1)
            lo, hi = np.quantile(medians, [.05, .95])
            result[key][label] = dict(mean=float(medians.mean()), p05=float(lo),
                                      p95=float(hi), medians=medians.tolist())
    np.savez_compressed(out / "channel_tv.npz", **arrays)
    return result


def propagate(bn, base, changes, skip):
    """Return differences vs soft output, preserving one unmodified shortcut."""
    if bn.training or base.shape != skip.shape or base.shape[0] != 1:
        raise ValueError("Expected fixed statistics and a single matching shortcut")
    values = torch.cat([base, base + changes])
    var = bn.running_var.double()
    normalized = F.batch_norm(values, bn.running_mean.double(), var,
                              bn.weight.double(), bn.bias.double(), eps=bn.eps)
    summed = normalized + skip.double()
    out = summed.relu()
    diffs = [v[1:] - v[:1] for v in (normalized, summed, out)]
    scale = bn.weight.double() / (var + bn.eps).sqrt()
    torch.testing.assert_close(diffs[0], changes * scale[None, :, None, None],
                               rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(diffs[1], diffs[0], rtol=1e-9, atol=1e-12)
    if (diffs[2].abs() > diffs[1].abs() + 1e-12).any():
        raise ValueError("ReLU expanded the perturbation")
    return [changes, *diffs]


class BlockStudy:
    def __init__(self):
        self.rows = defaultdict(list)

    def update(self, key, block, soft, changes, skip):
        conv = block.conv2
        base = F.conv2d(soft, conv.weight.double(),
                        conv.bias.double() if conv.bias is not None else None,
                        conv.stride, conv.padding, conv.dilation, conv.groups)
        diffs = propagate(block.bn2, base, torch.cat(changes), skip)
        self.rows[key].append(dict(n=base.numel(), sq=[
            d.square().flatten(1).sum(1).tolist() for d in diffs]))

    def finish(self, out, save):
        result = {}
        for key, rows in self.rows.items():
            if len(rows) != 101:
                raise ValueError("Missing images")
            n = sum(r["n"] for r in rows)
            ss = np.sum([r["sq"] for r in rows], axis=0)
            result[key] = {stage: {mask: sqrt(float(v) / n) for mask, v in zip(MASKS, row)}
                           for stage, row in zip(STAGES, ss)}
        if len(result) != 9:
            raise ValueError("Missing block contrasts")
        save(out / "block_rms.json", result)
        save(out / "block_per_image.json", self.rows)
