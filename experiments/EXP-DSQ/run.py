"""Temperature-dependent two-sided clipping before SoftStairs, using the shared CIFAR-100 protocol."""

import argparse
import math
import sys
from functools import partial
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from protocol import run
from softstairs_qat import SoftStairsQuantizer


class DSQQuantizer(SoftStairsQuantizer):
    def __init__(self, model, config, *, alpha, excluded_modules, formula="midpoint"):
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if formula not in ("midpoint", "legacy"):
            raise ValueError("unknown clipping formula")
        self.formula = formula
        self.alpha = alpha
        super().__init__(model, config, excluded_modules=excluded_modules)
        self._stairs = self._hook_fn
        self._hook_fn = self._bounded_stairs

    def clipping_bounds(self, temperature):
        lo, hi = self._get_q_min(), self._get_q_max()
        if self.formula == "legacy":
            factor = 1 + self.alpha * temperature
            return lo * factor, hi * factor
        delta = self.alpha * temperature * (hi - lo) / 2
        return lo - delta, hi + delta

    def _bounded_stairs(self, codes, temperature, *args):
        lower, upper = self.clipping_bounds(temperature)
        return self._stairs(codes.clamp(lower, upper), temperature, *args)

    @torch.no_grad()
    def estimate_quantization_errors(self):
        metrics = super().estimate_quantization_errors()
        lower, upper = self.clipping_bounds(self.t)
        below, above, below_final, above_final, count = 0, 0, 0, 0, 0
        for name, parameter in self.model.named_parameters():
            if self.is_quantized_parameter(name):
                codes = self.upscaled_parameter(name, parameter)
                below += (codes < lower).sum()
                above += (codes > upper).sum()
                below_final += (codes < self._get_q_min()).sum()
                above_final += (codes > self._get_q_max()).sum()
                count += codes.numel()
        metrics.update(alpha=self.alpha, lower_bound=lower, upper_bound=upper,
                       fraction_below_lower=float(below / count),
                       fraction_above_upper=float(above / count),
                       fraction_below_final=float(below_final / count),
                       fraction_above_final=float(above_final / count))
        return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--alpha", type=float, default=0.25)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--formula", choices=("midpoint", "legacy"), default="midpoint")
    options, remaining_args = parser.parse_known_args()
    sys.argv[1:] = remaining_args
    if options.baseline:
        label = "exp-baseline" if options.formula == "legacy" else "midpoint-v1-softstairs"
        run(SoftStairsQuantizer, Path(__file__), label)
    else:
        prefix = "dsq-temp" if options.formula == "legacy" else "midpoint-v1-dsq"
        factory = partial(DSQQuantizer, alpha=options.alpha, formula=options.formula)
        run(factory, Path(__file__), f"{prefix}-alpha-{options.alpha:g}")
