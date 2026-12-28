"""BoundaryStairs on the runner's affine weight grid."""

import torch

from experiments.BL.methods import Method
from softstairs_qat.core.quantizer import SoftStairsQuantizeFunction
from softstairs_qat import BoundaryStairs


class _BoundaryQuantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, stairs):
        ctx.save_for_backward(x)
        ctx.stairs = stairs
        return stairs.forward(x)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output * ctx.stairs.derivative(x.detach()), None


def quantize_weight(weight, scale, zero, qmin, qmax, *, t, alpha, distance_power, hard=False):
    """Use broadcastable qparams supplied by the method, with ties to even."""
    x = weight / scale + zero
    if hard:
        codes = x.round().clamp(qmin, qmax)
    elif alpha is None:
        codes = SoftStairsQuantizeFunction.apply(x.clamp(qmin, qmax), t, True, 1., 1.)
    else:
        stairs = BoundaryStairs(t, qmin, qmax, alpha, distance_power=distance_power)
        codes = _BoundaryQuantize.apply(x.clamp(qmin, qmax), stairs)
    return (codes - zero) * scale


class Weight(torch.nn.Module):
    def __init__(self, observer, cfg):
        super().__init__()
        self.observer = observer
        self.alpha = cfg["alpha"]
        self.power = cfg["distance_power"]
        self.steps = cfg["steps"]
        self.step = 0
        self.hard = False

    def get_extra_state(self):
        return self.step, self.steps, self.alpha, self.power

    def set_extra_state(self, state):
        self.step, self.steps, self.alpha, self.power = state

    @property
    def temperature(self):
        return 1 - 0.99 * self.step / self.steps

    def forward(self, weight):
        if self.training:
            with torch.no_grad():
                self.observer(weight.detach())
        obs = self.observer
        return quantize_weight(weight, obs.scale[:, None], obs.zero_point[:, None],
                               obs.quant_min, obs.quant_max, t=self.temperature,
                               alpha=self.alpha, distance_power=self.power, hard=self.hard)


class Stairs(Method):
    """Retain the BL observer, layer checks, AdamW and memory accounting."""
    def __init__(self, model, names, name, bits, cfg):
        if (name == "softstairs") != (cfg["alpha"] is None):
            raise ValueError("Inconsistent staircase")
        super().__init__(model, names, "torchqat", bits, cfg)
        self.layers = []
        for key in names:
            layer = model.get_submodule(key)
            if not isinstance(layer, torch.nn.Linear):
                raise TypeError(key)
            chain = layer.parametrizations.weight
            chain[0].disable_fake_quant()
            chain[0] = Weight(chain[0], cfg)
            self.layers.append(chain)

    def hard(self, enabled):
        for chain in self.layers:
            chain[0].hard = enabled

    @torch.no_grad()
    def sample(self):
        # One deterministic column per 128 inputs, per output channel.
        xs, grads = [], []
        for chain in self.layers:
            w, obs = chain.original, chain[0].observer
            xs.append((w[:, ::128] / obs.scale[:, None]).flatten())
            grads.append(w.grad[:, ::128].flatten())
        return torch.cat(xs), torch.cat(grads)

    def update(self, t, lr, decay):
        first = self.layers[0][0]
        if t != first.step + 1 or t > first.steps:
            raise ValueError("Unexpected optimizer step")
        measure = t == 1 or t % 100 == 0 or t == first.steps
        if measure:
            x, grad = self.sample()
        stats = super().update(t, lr, decay)
        stats["temperature"] = first.temperature
        for chain in self.layers:
            chain[0].step = t
        if measure:
            lo, hi = first.observer.quant_min, first.observer.quant_max
            clipped = x.clamp(lo, hi)
            codes = clipped.round()
            after, _ = self.sample()
            stats.update(transition_rate=float((after.round().clamp(lo, hi) != codes).float().mean()),
                         rounding_mae=float((clipped - codes).abs().mean()),
                         clipping_mae=float((x - clipped).abs().mean()),
                         edge_rate=float(((codes == lo) | (codes == hi)).float().mean()),
                         grad_rms=float(grad.square().mean().sqrt()))
        return stats
