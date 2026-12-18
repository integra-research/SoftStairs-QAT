"""Train Inception V3 on CIFAR-100 with a learned temperature multiplier.

Compare top-1 accuracy after fake_quantize() to the exp baseline. Both
runs use the same exponential schedule, split, and optimization settings.
Run from the repo with .venv/bin/python experiments/EXP-LSQ/run.py --seed 0.
Use --theta-l1 1 for the mean absolute theta penalty.\nThe script writes configuration, split, step/epoch metrics and per-weight theta distributions in artifacts/.
Pass --smoke --device cpu for an offline synthetic integration check.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from experiments.BL.protocol import run
from softstairs_qat import SoftStairsQuantizer


class LearnedTemperatureQuantizer(SoftStairsQuantizer):
    def __init__(self, model, config, **kwargs):
        super().__init__(model, config, **kwargs)
        self.theta_keys = {}
        model.temperature_theta = nn.ParameterDict()
        for name, weight in tuple(model.named_parameters()):
            if self.is_quantized_parameter(name):
                key = str(len(self.theta_keys))
                self.theta_keys[name] = key
                model.temperature_theta[key] = nn.Parameter(torch.zeros_like(weight))
        self.previous_theta = {}

    def _apply_rounding(self, parameter_name, codes, t, frequency):
        theta = self.model.temperature_theta[self.theta_keys[parameter_name]]
        effective_t = min(self.config.t_start, t) * (2 * theta.sigmoid())
        return super()._apply_rounding(parameter_name, codes, effective_t, frequency)

    @torch.no_grad()
    def theta_statistics(self, epoch):
        # Fixed bins keep epochs comparable. Underflow and overflow go into the end bins.
        ranges = {"theta": (-8.0, 8.0), "delta_theta": (-1.0, 1.0)}
        bins = 80
        histograms = {name: None for name in ranges}
        tensors = {}
        count = 0
        temperature_sum = 0.0
        for name, key in self.theta_keys.items():
            theta = self.model.temperature_theta[key].detach()
            previous = self.previous_theta.get(key)
            delta = theta if previous is None else theta - previous
            self.previous_theta[key] = theta.clone()
            size = theta.numel()
            count += size
            temperature_sum += (2 * theta.sigmoid()).sum().item()
            tensors[name] = {
                "count": size, "mean_theta": theta.mean().item(),
                "mean_delta_theta": delta.mean().item(),
                "std_delta_theta": delta.std(unbiased=False).item(),
                "fraction_decreasing": (delta < 0).float().mean().item(),
            }
            for metric, values in (("theta", theta), ("delta_theta", delta)):
                low, high = ranges[metric]
                histogram = torch.histc(values.clamp(low, high), bins=bins, min=low, max=high)
                if histograms[metric] is None:
                    histograms[metric] = histogram
                else:
                    histograms[metric].add_(histogram)

        return {
            "epoch": epoch, "step": self.current_step, "count": count,
            "effective_temperature_mean": min(self.config.t_start, self.get_current_t()) * temperature_sum / count,
            "histograms": {metric: {"range": ranges[metric], "counts": values.cpu().tolist()}
                           for metric, values in histograms.items()},
            "tensors": tensors,
        }


if __name__ == "__main__":
    run(LearnedTemperatureQuantizer, Path(__file__), "learned-temperature", supports_theta_l1=True)
