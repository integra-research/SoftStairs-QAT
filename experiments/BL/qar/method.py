"""QAR, Algorithm 1 and Eq. 8. Keep only the integer endpoint between steps."""
import torch
from torch import nn


def probability(route, code, scale, limit, lr, gamma):
    feasible = (code - route.sign()).abs() <= limit
    a = route.abs() * feasible
    if gamma:
        # Row maximum cancels in the ratio and prevents overflow at gamma=16.
        power = (a / a.amax(1, keepdim=True).clamp_min(1e-30)).pow(gamma)
        a = a * power / power.mean(1, keepdim=True).clamp_min(1e-30)
    return (lr * a / scale).clamp(max=1)


class Endpoint(nn.Module):
    def __init__(self, layer, bits, gamma, betas):
        super().__init__()
        self.limit = 2 ** (bits - 1) - 1
        self.gamma, self.betas = gamma, betas
        w = layer.weight.detach()
        self.register_buffer("scale", w.abs().amax(1, keepdim=True).clamp_min(1e-12) / self.limit)
        self.register_buffer("code", (w / self.scale).round().to(torch.int8))
        self.bias = layer.bias
        self.route_state = {}
        self.current = None

    def forward(self, x):
        if self.training and self.current is not None:
            raise RuntimeError("QAR expects one forward per selected layer per update")
        weight = self.code * self.scale
        if self.training:
            self.current = weight.requires_grad_()
        return nn.functional.linear(x, weight, self.bias)

    @torch.no_grad()
    def step(self, t, lr):
        g = self.current.grad
        self.current = None
        b1, b2 = self.betas
        if not self.route_state:
            self.route_state.update(m=torch.zeros_like(g), v=torch.zeros_like(g))
        m = self.route_state["m"].lerp_(g, 1-b1)
        v = self.route_state["v"].mul_(b2).addcmul_(g, g, value=1-b2)
        u = (m / (1-b1**t)) / ((v / (1-b2**t)).sqrt() + 1e-8)
        p = probability(u, self.code, self.scale, self.limit, lr, self.gamma)
        self.code.sub_((torch.bernoulli(p) * u.sign()).to(torch.int8))
