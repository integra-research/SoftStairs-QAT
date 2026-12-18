"""PyTorch weight-only QAT for the shared baseline protocol."""

import torch
from torch import nn
from torch.ao.quantization import FakeQuantize, MovingAveragePerChannelMinMaxObserver
from torch.nn.utils import parametrize


class TorchWeightQAT:
    weight_fake_quant_only = True

    def __init__(self, model, bits):
        self.current_step = 0
        self.qmin = -(2 ** (bits - 1))
        self.qmax = 2 ** (bits - 1) - 1
        self.observers = []
        for module in list(model.modules()):
            if not isinstance(module, (nn.Conv2d, nn.Linear)):
                continue
            fake_quant = FakeQuantize(
                observer=MovingAveragePerChannelMinMaxObserver,
                quant_min=self.qmin,
                quant_max=self.qmax,
                dtype=torch.qint8,
                qscheme=torch.per_channel_symmetric,
                ch_axis=0,
            ).to(module.weight.device)
            parametrize.register_parametrization(module, "weight", fake_quant)
            self.observers.append(fake_quant)

    def observe(self, enabled):
        for fake_quant in self.observers:
            fake_quant.enable_observer(enabled)

    def step(self):
        self.current_step += 1
