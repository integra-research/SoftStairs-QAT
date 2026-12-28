"""DSQ clipping in code coordinates, including hypothetical unsigned windows."""

import pytest
import torch
from torch import nn

from run import DSQQuantizer
from softstairs_qat import QuantizationConfig


class UnsignedDSQ(DSQQuantizer):
    def _get_q_min(self):
        return 0

    def _get_q_max(self):
        return 2 ** self.config.n_bits - 1


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("cls", [DSQQuantizer, UnsignedDSQ])
def test_midpoint(bits, cls):
    n = 2 ** bits
    lo = -n // 2 if cls is DSQQuantizer else 0
    hi = lo + n - 1
    model = nn.Sequential(nn.Linear(n + 2, 1, bias=False))
    cfg = QuantizationConfig(type="naive", n_bits=bits, n_steps=10)
    q = cls(model, cfg, alpha=0.25, excluded_modules=set())
    for t in (1., 0.5, 0.):
        delta = (n - 1) * t / 8
        assert q.clipping_bounds(t) == (lo - delta, hi + delta)
    x = torch.tensor([lo - n, lo - 0.1, hi + 0.1, hi + n], requires_grad=True)
    q._hook_fn(x, 0.5).sum().backward()
    assert (x.grad[1:3] > 0).all()
    assert (x.grad[[0, 3]] == 0).all()
    # Present every integer code and both outliers to the actual hard path.
    z = torch.tensor([[lo - n, *range(lo, hi + 1), hi + n]], dtype=torch.float)
    q._scales["0.weight"] = torch.ones(1)
    q._zero_points["0.weight"] = torch.zeros(1)
    with torch.no_grad():
        next(model.parameters()).copy_(z)
        q.fake_quantize()
    torch.testing.assert_close(model[0].weight, z.clamp(lo, hi))
    q.formula = "legacy"
    assert q.clipping_bounds(0.5) == (lo * 1.125, hi * 1.125)
    for q.formula in ("midpoint", "legacy"):
        q.alpha = 0.
        assert q.clipping_bounds(1.) == (lo, hi)
