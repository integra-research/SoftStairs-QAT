"""BoundaryStairs on the runner's affine weight grid."""

import torch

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
    else:
        stairs = BoundaryStairs(t, qmin, qmax, alpha, distance_power=distance_power)
        codes = _BoundaryQuantize.apply(x.clamp(qmin, qmax), stairs)
    return (codes - zero) * scale
