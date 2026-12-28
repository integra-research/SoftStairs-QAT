"""Common adapter for the four independent method packages."""
import math

import torch
from torch import nn
from torch.nn.utils import parametrize

from .qar.method import Endpoint
from .resqadam.method import ResQAdam
from .torchqat.method import TorchWeightQAT
from .trs.method import Controller, FixedPoint


class GroupLSQ(nn.Module):
    """Asymmetric groupwise weights with learned LSQ scale and fixed zero point."""
    def __init__(self, weight, bits, group):
        super().__init__()
        self.high = 2**bits - 1
        self.group = group
        w = weight.detach().reshape(-1, group)
        lo = w.amin(1, keepdim=True).clamp(max=0)
        hi = w.amax(1, keepdim=True).clamp(min=0)
        self.scale = nn.Parameter(((hi-lo)/self.high).clamp_min(1e-8))
        self.register_buffer("zero", (-lo/self.scale.detach()).round())

    def forward(self, w):
        s = self.scale.clamp_min(1e-8)
        s = s.detach() + (s-s.detach()) / math.sqrt(self.group*self.high)
        z = (w.reshape(-1,self.group)/s + self.zero).clamp(0,self.high)
        q = z + (z.round()-z).detach()
        return ((q-self.zero)*s).view_as(w)


class Method:
    def __init__(self, model, names, name, bits, cfg):
        layers = {key:model.get_submodule(key) for key in names}
        if not layers or len(layers) != len(names):
            raise ValueError("Provide unique layer paths")
        if any(not isinstance(m, (nn.Linear, nn.Conv2d)) for m in layers.values()):
            raise TypeError("Only Linear and Conv2d are supported")
        weights = [m.weight for m in layers.values()]
        selected = set(weights)
        if (len(selected) != len(weights) or not all(p.requires_grad for p in weights)
                or sum(p in selected for _, p in model.named_parameters(remove_duplicate=False)) != len(weights)):
            raise ValueError("Selected kernels must be trainable and untied")
        self.opts, self.endpoints = [], []
        self.controller = self.observer = None
        lr = cfg["lr"]
        if name == "torchqat":
            self.observer = TorchWeightQAT(nn.ModuleList(layers.values()), bits)
        elif name == "trs":
            if bits != 2 or any(not isinstance(m,nn.Conv2d) for m in layers.values()):
                raise ValueError("This TRS implementation supports W2A2 convolutions")
            for m in layers.values():
                parametrize.register_parametrization(m, "weight", FixedPoint(m.weight))
                m.add_module("activation_q", FixedPoint(m.weight.new_ones(1), True))
                m.register_forward_pre_hook(lambda module, args: (module.activation_q(args[0]),))
            self.controller = Controller(list(layers.values()), lr, cfg["ema"], cfg["factor"])
        elif name == "qar":
            for key, layer in layers.items():
                if not isinstance(layer,nn.Linear):
                    raise TypeError("QAR requires Linear")
                endpoint = Endpoint(layer, bits, cfg["gamma"][str(bits)], cfg["betas"])
                parent, _, attr = key.rpartition(".")
                setattr(model.get_submodule(parent), attr, endpoint)
                self.endpoints.append(endpoint)
        elif name == "resqadam":
            for m in layers.values():
                if not isinstance(m, nn.Linear) or m.in_features % cfg["group"]:
                    raise ValueError("Group size must divide the input width of each Linear")
                parametrize.register_parametrization(m, "weight", GroupLSQ(m.weight,bits,cfg["group"]))
            self.opts.append(ResQAdam(weights, lr, cfg["betas"], cfg["rank"],cfg["refresh"],cfg["weight_decay"]))
        else:
            raise ValueError(name)
        params = [p for p in model.parameters() if p.requires_grad]
        rest = [p for p in params if p not in selected]
        if name == "trs":
            self.opts.append(torch.optim.SGD([{"params":weights},{"params":rest}],
                                             lr=lr, momentum=cfg["momentum"], weight_decay=cfg["weight_decay"]))
        else:
            if name == "torchqat":
                rest = params
            if rest:
                self.opts.append(torch.optim.AdamW(rest, lr=lr, betas=tuple(cfg["betas"]),
                                                   weight_decay=cfg["weight_decay"]))

    def observe(self, active):
        if self.observer:
            self.observer.observe(active)

    def update(self, t, lr, decay):
        for opt in self.opts:
            for group in opt.param_groups:
                group["lr"] = lr
        metrics = {"lr":lr}
        if self.controller:
            talr, rate = self.controller.update(decay)
            self.opts[0].param_groups[0]["lr"] = talr
            metrics.update(talr=talr, transition_rate=rate)
        for endpoint in self.endpoints:
            endpoint.step(t, lr)
        for opt in self.opts:
            opt.step()
        return metrics

    def state_bytes(self):
        states = [s for opt in self.opts for s in opt.state.values()]
        states.extend(m.route_state for m in self.endpoints)
        return sum(t.nbytes for state in states for t in state.values() if torch.is_tensor(t))
