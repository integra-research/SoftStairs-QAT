from __future__ import annotations

from dataclasses import dataclass

import torch
import math

from dataclasses import dataclass 

@dataclass(frozen=True)
class QuantizationParams:
    """Immutable affine quantization parameters for a weight tensor."""

    scale: torch.Tensor
    zero_point: torch.Tensor
    q_min: int
    q_max: int


class QuantizationParamsCalculator:
    """Computes per-tensor scale and zero-point for integer quantization."""

    def compute(
        self,
        tensor: torch.Tensor = None,
        scale: int = None,
        n_bits: int = None,
        symmetric: bool = True,
        min_val: torch.Tensor = None,
        max_val: torch.Tensor = None,
    ) -> QuantizationParams:
        """Derive quantization parameters from tensor statistics.

        Args:
            tensor: Weight tensor to quantize.
            n_bits: Bit width of the target integer representation.
            symmetric: Whether to use symmetric (signed-only) quantization.

        Returns:
            Quantization parameters for the provided tensor.
        """
        if not (scale or n_bits):
            raise ValueError('Either `scale` or `n_bits` must be specified')
        if n_bits is None:
            n_bits = math.ceil(math.log2(scale)) + 1

        q_min = -2 ** (n_bits - 1)
        q_max = 2 ** (n_bits - 1) - 1

        if scale is None:
            scale = q_max - q_min

        if min_val is None or max_val is None:
            if tensor is None:
                raise ValueError(
                    'Either `tensor` or both `min_val` and `max_val` must be provided'
                )
            min_val = tensor.min()
            max_val = tensor.max()

        if symmetric:
            # max_abs = torch.max(torch.abs(tensor))
            # if max_abs > 0:
            #     scale = q_max / max_abs
            # else:
            #     # All-zero tensor: any positive scale keeps every code at zero
            #     # (z = 0 for all weights); avoid a division by zero.
            #     scale = torch.tensor(1.0, dtype=tensor.dtype, device=tensor.device)
            # zero_point = torch.tensor(0, dtype=tensor.dtype, device=tensor.device)
            max_abs = torch.maximum(min_val.abs(), max_val.abs())
            scale = torch.where(
                max_abs > 0,
                q_max / max_abs,
                torch.ones_like(max_abs),
            )
            zero_point = torch.zeros_like(scale)
        else:
            # min_val = tensor.min()
            # max_val = tensor.max()
            # # eps = 1e-6
            # # min_val = min_val - eps
            # # max_val = max_val + eps
            # scale = scale / (max_val - min_val) 
            # if scale == 0 or torch.isinf(scale):
            #     scale = torch.tensor(1.0, dtype=tensor.dtype, device=tensor.device)
            # # anchor the affine map inside the code window: z(min) = q_min,
            # # z(max) = q_max (z = W * scale + zero_point). A constant offset
            # # (the previous -(max-min)/2*scale) leaves the window unused and
            # # pushes a large fraction of weights out of [q_min, q_max].
            # zero_point = q_min - min_val * scale
            # # zero_point = torch.clamp(zero_point, q_min, q_max)
            span = max_val - min_val
            scale = scale / span                 
            scale = torch.where(
                torch.isfinite(scale) & (scale > 0),
                scale,
                torch.ones_like(scale),
            )
            zero_point = q_min - min_val * scale

        safety_gap = 1

        return QuantizationParams(
            scale=scale * safety_gap,
            zero_point=zero_point,
            q_min=q_min,
            q_max=q_max,
        )