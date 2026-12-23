"""Streaming diagnostics for complete feature maps through residual blocks."""
from collections import defaultdict
from math import sqrt

import torch
from block_study import BlockStudy, channel_summary
from torch.nn.functional import conv2d


def convolve_changes(module, delta, ties):
    """Output differences for all, only ties, only non-ties. Bias cancels."""
    batch = torch.cat([delta, delta * ties, delta * ~ties])
    outputs = conv2d(batch, module.weight.double(), None, module.stride,
                     module.padding, module.dilation, module.groups)
    full, mid, other = outputs.chunk(3)
    torch.testing.assert_close(full, mid + other, atol=1e-12, rtol=1e-10)
    return full, mid, other


def histogram(ids, positions, size, bins):
    # The extra column counts exact midpoints independently of the bins.
    index = ids * bins + (positions * bins).long()
    counts = torch.bincount(index, minlength=size * bins).view(size, bins)
    ties = torch.bincount(ids[positions == .5], minlength=size)
    return torch.cat((counts, ties[:, None]), dim=1)


def distribution(row):
    counts, ties = row[:-1], int(row[-1])
    n = int(counts.sum())
    tv = (counts.double() / n - 1 / len(counts)).abs().sum().item() / 2 if n else None
    return dict(n=n, ties=ties, tie_rate=ties / n if n else None, tv=tv, hist=counts.tolist())


class LayerStudy:
    paths = ("FP32-FP16", "FP32-BF16", "FP16-BF16")

    def __init__(self, locate, smooth, types, bins):
        self.locate, self.smooth = locate, smooth
        self.types, self.bins = types, bins
        self.groups = {}
        self.samples = defaultdict(list)
        self.blocks = BlockStudy()

    def update(self, layer, module, raw, block, skip):
        if raw.shape[0] != 1 or module.padding_mode != 'zeros':
            raise ValueError("Expected one image and zero padding")
        for pair in self.paths:
            src, dst = pair.split("-")
            x = raw.to(self.types.get(src, torch.float32)).double()
            if not (x.abs() <= torch.finfo(self.types[dst]).max).all():
                raise ValueError("Nonfinite or out-of-range activation")
            u, width, hard = self.locate(x, dst)
            torch.testing.assert_close(hard, x.to(self.types[dst]).double(), rtol=0, atol=0)
            ties = u == .5
            soft = self.smooth(x, u, width, .01)
            delta = hard - soft
            full, mid, other = convolve_changes(module, delta, ties)
            key = layer + "/" + pair
            self.blocks.update(key, block, soft, (full, mid, other), skip)
            self.samples[key].append(dict(
                outputs=full.numel(), inputs=x.numel(), nonzero=int((x != 0).sum()),
                ties=int(ties.sum()), all_sq=float(full.square().sum()),
                mid_sq=float(mid.square().sum()), other_sq=float(other.square().sum()),
                cross=float((mid * other).sum())))
            if src == "FP32":
                mask = x != 0
                channels = x.size(1)
                ids = torch.arange(channels).view(1, -1, 1, 1).expand_as(x)[mask]
                powers = torch.frexp(x[mask].abs())[1].long() - 1
                positions = u[mask]
                ch = histogram(ids, positions, channels, self.bins)
                orders = histogram(powers + 149, positions, 277, self.bins)
                zeros = (~mask).sum(dim=(0, 2, 3))
                if key not in self.groups:
                    self.groups[key] = (ch, orders, zeros)
                else:
                    for total, part in zip(self.groups[key], (ch, orders, zeros)):
                        total.add_(part)

    def finish(self, out, save):
        groups, summary = {}, {}
        for key, rows in self.samples.items():
            if len(rows) != 101:
                raise ValueError("Incomplete image coverage")
            total = {field: sum(row[field] for row in rows) for field in rows[0]}
            n = total["outputs"]
            for field in ("all", "mid", "other"):
                total[field + "_rms"] = sqrt(total[field + "_sq"] / n)
            total["mean_product"] = total["cross"] / n
            summary[key] = total
        for key, (channels, orders, zeros) in self.groups.items():
            torch.testing.assert_close(channels.sum(0), orders.sum(0))
            pooled = distribution(channels.sum(0))
            if (pooled["n"] != summary[key]["nonzero"] or pooled["ties"] != summary[key]["ties"]
                    or pooled["n"] + int(zeros.sum()) != summary[key]["inputs"]):
                raise ValueError("Invalid group counts")
            groups[key] = dict(pooled=pooled, zeros=int(zeros.sum()),
                               channels=[dict(channel=i, zeros=int(zeros[i]), **distribution(row))
                                         for i, row in enumerate(channels)],
                               orders=[dict(k=i - 149, **distribution(row))
                                       for i, row in enumerate(orders) if row.sum()])
        if len(summary) != 9 or len(groups) != 6:
            raise ValueError("Incomplete layer study")
        save(out / "output_changes.json", summary)
        save(out / "per_image.json", self.samples)
        save(out / "strata.json", groups)
        self.blocks.finish(out, save)
        save(out / "equal_channels.json", channel_summary(groups, out))
