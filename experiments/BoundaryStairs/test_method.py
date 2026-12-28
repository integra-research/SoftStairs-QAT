import pytest
import torch

from experiments.BoundaryStairs.method import quantize_weight
from softstairs_qat import BoundaryStairs
from softstairs_qat.core.quantizer import SoftStairsQuantizeFunction


@pytest.fixture(params=[(-2, 1), (-8, 7), (0, 3), (0, 15)])
def grid(request):
    lo, hi = request.param
    scale = torch.tensor([[0.125], [0.25]], dtype=torch.float64)
    zero = 0 if lo < 0 else (hi + 1) // 2
    x = torch.linspace(lo - 1, hi + 1, (hi - lo + 2) * 8 + 1, dtype=scale.dtype)
    w = torch.nn.Parameter((x - zero) * scale)
    return w, scale, zero, lo, hi


@pytest.mark.parametrize("alpha", [0.25, 0.5, 1.0])
@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("t", [1.0, 0.4, 0.01])
def test_weight_gradient(grid, alpha, power, t):
    w, scale, zero, lo, hi = grid
    y = quantize_weight(*grid, t=t, alpha=alpha, distance_power=power)
    upstream = torch.linspace(-1, 2, w.numel(), dtype=w.dtype).view_as(w)
    y.backward(upstream)
    x = w / scale + zero
    clipped = x.clamp(lo, hi)
    if alpha == 1:
        codes = SoftStairsQuantizeFunction.apply(clipped, t, True, 1., 1.)
        reference = (codes - zero) * scale
        expected, = torch.autograd.grad(reference, w, upstream)
    else:
        stairs = BoundaryStairs(t, lo, hi, alpha, distance_power=power)
        reference = (stairs.forward(clipped) - zero) * scale
        expected = upstream * stairs.derivative(clipped) * ((x >= lo) & (x <= hi))
    torch.testing.assert_close(y, reference)
    torch.testing.assert_close(w.grad, expected)
    assert torch.isfinite(y).all() and torch.isfinite(w.grad).all()
    before = w.detach().clone()
    torch.optim.AdamW([w], lr=0.001, weight_decay=0).step()
    assert torch.isfinite(w).all() and not torch.equal(before, w)


@torch.no_grad()
@pytest.mark.parametrize("t", [0., 0.4])
def test_hard_eval(grid, t):
    w, scale, zero, lo, hi = grid
    original = w.clone()
    cfg = dict(t=t, alpha=0.25, distance_power=2)
    soft = quantize_weight(*grid, **cfg)
    hard = quantize_weight(*grid, **cfg, hard=True)
    codes = hard / scale + zero
    assert torch.equal(codes, (original / scale + zero).round().clamp(lo, hi))
    assert codes.unique().numel() == hi - lo + 1
    assert not torch.equal(soft, hard)
    assert torch.equal(original, w)
    assert torch.equal(soft, quantize_weight(*grid, **cfg))
