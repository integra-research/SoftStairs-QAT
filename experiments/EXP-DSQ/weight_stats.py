"""Epoch snapshots for the 4-bit Food-101 clipping ablation."""

import numpy as np
import torch


def describe(values, edges):
    counts, _ = np.histogram(values, bins=edges)
    return dict(mean=float(values.mean(dtype=np.float64)),
                std=float(values.std(dtype=np.float64)),
                min=float(values.min()), max=float(values.max()),
                percentiles=np.percentile(values, [1, 5, 50, 95, 99]).tolist(),
                histogram=counts.tolist(),
                underflow=int((values < edges[0]).sum()),
                overflow=int((values > edges[-1]).sum()))


@torch.no_grad()
def weight_snapshot(q, epoch):
    """Use original parameters and reproduce the code path in fake_quantize."""
    lo, hi = q._get_q_min(), q._get_q_max()
    bounds = q.clipping_bounds(q.t) if hasattr(q, "clipping_bounds") else (lo, hi)
    lower, upper = map(float, bounds)
    raw_edges = np.linspace(-0.25, 0.25, 101)
    code_edges = np.linspace(-12, 12, 97)

    def summarize(raw, z, codes):
        return dict(count=raw.size, raw=describe(raw, raw_edges),
                    scaled=describe(z, code_edges),
                    below_current=float((z < lower).mean()),
                    above_current=float((z > upper).mean()),
                    below_final=float((z < lo).mean()),
                    above_final=float((z > hi).mean()),
                    fake_quant_counts=np.bincount(codes - lo, minlength=hi-lo+1).tolist())

    layers, samples = {}, []
    for name, p in q.model.named_parameters():
        if not q.is_quantized_parameter(name):
            continue
        z = q.upscaled_parameter(name, p)
        soft = q._hook_fn(z, q.t, q.config.normalized, q.config.async_t_factor, q._f)
        base = q._base_parameter_name(name)
        codes = soft.clamp(q._q_min[base], q._q_max[base]).round()
        arrays = (p.detach().float().cpu().numpy().ravel(),
                  z.float().cpu().numpy().ravel(),
                  codes.to(torch.int8).cpu().numpy().ravel())
        layers[name] = summarize(*arrays)
        samples.append(arrays)
    return dict(epoch=epoch, temperature=float(q.t), current_bounds=[lower, upper],
                final_bounds=[lo, hi], code_labels=list(range(lo, hi+1)),
                percentile_levels=[1, 5, 50, 95, 99], raw_edges=raw_edges.tolist(),
                scaled_edges=code_edges.tolist(), layers=layers,
                overall=summarize(*(np.concatenate(parts) for parts in zip(*samples))))
