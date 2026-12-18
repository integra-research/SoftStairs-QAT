"""Lee et al., Algorithm 1 and Eq. 13. Only the latent kernels use TALR."""
import math

import torch
from torch import nn


class FixedPoint(nn.Module):
    def __init__(self, x, activation=False):
        super().__init__()
        self.lo, self.hi, self.gamma = (0, 3, 4) if activation else (-2, 1, 2)
        scale = 2 * x.detach().abs().mean() / math.sqrt(self.hi)
        self.scale = nn.Parameter(scale.clamp_min(1e-8), requires_grad=activation)

    def forward(self, x):
        y = (self.gamma * x / self.scale.clamp_min(1e-8)).clamp(self.lo, self.hi)
        return (y + (y.round() - y).detach()) / self.gamma


class Controller:
    def __init__(self, kernels, lr, momentum, factor):
        self.kernels = kernels
        self.lr = self.eta = lr
        self.momentum = momentum
        self.target = factor * math.sqrt(2)
        self.ema = 0.
        self.previous = None

    @torch.no_grad()
    def update(self, decay):
        codes = torch.cat([(m.weight * 2).flatten().to(torch.int8) for m in self.kernels])
        rate = 0.
        if self.previous is not None:
            rate = (codes != self.previous).float().mean().item()
            self.ema += (1 - self.momentum) * (rate - self.ema)
            self.lr = max(0., self.lr + self.eta * (self.target * decay - self.ema))
        self.previous = codes
        return self.lr, rate
