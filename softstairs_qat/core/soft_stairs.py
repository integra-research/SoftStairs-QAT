from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

def softstairs_naive(x, t, normalized=False, async_t_factor=1., frequency=1.):
     """Function which aplies SS according to autograd. normalized is deprecated"""
     return x + (1 / (math.pi * frequency)) * torch.atan2(
            -(1 - t) * torch.sin(2 * math.pi * frequency * x),
            t + 2 * (1 - t) * torch.square(torch.cos(math.pi * frequency * x))
        )


def _soft_stairs_derivative(x, t, normalized):
    denominator = t * t + 4 * (1 - t) * torch.square(torch.cos(math.pi * x))
    numerator = t * t if normalized else (2 - t) * t
    return numerator / denominator


class SoftStairs:
    """Differentiable approximation of a quantization staircase.

    The forward map blends a periodic atan2 correction with an optional linear
    term subtraction (modified variant) to control bias near the origin.
    """

    def __init__(
        self,
        t: float = 0.01,
        normalized: bool = False,
        async_t_factor: float = 1.,
    ) -> None:
        """Initialize SoftStairs parameters.

        Args:
            t: Temperature parameter in (0, 1); values closer to 0 yield
                narrower derivative peaks near quantization boundaries.
            normalized: Whether the backward surrogate uses the normalized
                numerator (see ``derivative``).
            async_t_factor: Multiplier applied to ``t`` in the backward
                derivative only.
        """
        self.t = t
        self.normalized = normalized
        self.async_t_factor = async_t_factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the SoftStairs forward map.

        Args:
            x: Input tensor in normalized quantization coordinates.

        Returns:
            Soft-rounded tensor with the same shape as ``x``.
        """
        result = x + (1 / math.pi) * torch.atan2(
            -(1 - self.t) * torch.sin(2 * math.pi * x),
            self.t + 2 * (1 - self.t) * torch.square(torch.cos(math.pi * x))
        )
        return result

    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the SoftStairs derivative used during backpropagation.

        Args:
            x: Input tensor in normalized quantization coordinates.
        Returns:
            Element-wise derivative with the same shape as ``x``.
        """
        t = self.t * self.async_t_factor
        t = min(t, 1)

        return _soft_stairs_derivative(x, t, self.normalized)
    
    def second_derivative(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the derivative of the SoftStairs backward derivative.

        This corresponds to the second derivative of the surrogate
        used during backpropagation for normalized=False.
        """
        t = self.t * self.async_t_factor
        t = min(t, 1)

        cos_x = torch.cos(math.pi * x)
        sin_2x = torch.sin(2 * math.pi * x)

        den = t * t + 4 * (1 - t) * torch.square(cos_x)

        nom = (2 - t) * t

        second_deriv = (
            4 * math.pi * nom * (1 - t) * sin_2x
            / torch.square(den)
        )

        return second_deriv
    
    @torch.no_grad()
    def trainable_parameters_proportion(self, threshold: float):
        threshold = torch.scalar_tensor(threshold)
        if self.normalized:
            prop = 1 - torch.acos(((self.t ** 2) / threshold - 1 - (1 - self.t) ** 2) / (2 * (1 - self.t))) / math.pi
        else:
            threshold = torch.exp(threshold)
            prop = 1 - torch.acos(((self.t ** 2) * (2 + self.t) / threshold / self.t - 1 - (1 - self.t) ** 2) / 2 / (1 - self.t)) / math.pi 
        return prop
            


class BoundaryStairs:
    """SoftStairs with colder temperatures toward the ends of the code range.

    The temperature falls from t to alpha * t with normalized distance from
    the code-range midpoint, raised to distance_power (1 or 2).
    Derivative returns the normalized backward surrogate with the local
    temperature held fixed.
    """

    def __init__(self, t: float, q_min: int, q_max: int, alpha: float, *, distance_power: int = 1) -> None:
        if not 0 <= t <= 1:
            raise ValueError("t must be in [0, 1]")
        if q_min >= q_max:
            raise ValueError("q_min must be smaller than q_max")
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if distance_power not in (1, 2):
            raise ValueError("distance_power must be 1 (linear) or 2 (quadratic)")
        self.t = t
        self.q_min = q_min
        self.q_max = q_max
        self.alpha = alpha
        self.distance_power = distance_power

    def local_temperature(self, x: torch.Tensor) -> torch.Tensor:
        midpoint = (self.q_min + self.q_max) / 2
        half_range = (self.q_max - self.q_min) / 2
        radius = ((x - midpoint).abs() / half_range).clamp(max=1)
        return self.t * (1 - (1 - self.alpha) * radius.pow(self.distance_power))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the staircase, using its pointwise limit at t=0."""
        if self.t == 0:
            lower = x.floor()
            fraction = x - lower
            return torch.where(fraction == 0.5, x, lower + (fraction > 0.5))
        return softstairs_naive(x, self.local_temperature(x.detach()))

    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the normalized backward surrogate, including its limit."""
        if self.t == 0:
            return (x - x.floor() == 0.5).to(x.dtype)
        return _soft_stairs_derivative(x, self.local_temperature(x), normalized=True)


class SoftStairsShifted(SoftStairs):
    """Half-period-shifted staircase: rounds toward the half-integers.

    ``Shifted(x) = SoftStairs(x + 0.5) - 0.5``, so its exact Jacobian swaps the
    cos² phase of the base surrogate for sin²: ≈ ``t/2`` at the half-integer
    attractors (wells) and up to ``(2-t)/t`` (exact) or ``1`` (normalized) at the
    integer boundaries.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the shifted SoftStairs forward map.

        Args:
            x: Input tensor in normalized quantization coordinates.

        Returns:
            Soft-rounded tensor with the same shape as ``x``.
        """
        result = x + (1 / math.pi) * torch.atan2(
            (1 - self.t) * torch.sin(2 * math.pi * x),
            self.t + 2 * (1 - self.t) * torch.square(torch.sin(math.pi * x))
        )
        return result

    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        """Exact-phase derivative of the shifted staircase (sin² denominator).

        Args:
            x: Input tensor in normalized quantization coordinates.
        Returns:
            Element-wise derivative with the same shape as ``x``.
        """
        t = self.t * self.async_t_factor
        t = min(t, 1)

        den = (t * t + 4 * (1 - t) * torch.square(torch.sin(math.pi * x)))
        if self.normalized:
            nom = t * t
        else:
            nom = (2 - t) * t
        return nom / den

    def second_derivative(self, x: torch.Tensor) -> torch.Tensor:
        """Second derivative of the shifted backward surrogate.

        Phase-shifted variant of :meth:`SoftStairs.second_derivative`:
        ``sin(2π(x + 1/2)) = -sin(2πx)`` flips the sign.
        """
        t = self.t * self.async_t_factor
        t = min(t, 1)

        sin_x = torch.sin(math.pi * x)
        sin_2x = torch.sin(2 * math.pi * x)

        den = t * t + 4 * (1 - t) * torch.square(sin_x)

        nom = (2 - t) * t

        second_deriv = (
            -4 * math.pi * nom * (1 - t) * sin_2x
            / torch.square(den)
        )

        return second_deriv


class ScaledSoftStairs(SoftStairs):
    """SoftStairs on a rescaled lattice: ``S_{t,s}(x) = S_{t,1}(s x) / s``.

    This is the only place carrying the frequency/lattice-scale logic. The
    scale ``s`` multiplies the staircase frequency: steps of height ``1 / s``
    at spacing ``1 / s``, so ``s = 2`` doubles the quantization level density
    (a frequency-homotopy continuation towards ``s = 1``, which recovers the
    original SoftStairs exactly -- bit-identical, since multiplying and
    dividing by 1 is exact in floating point).

    The backward derivative stays the exact Jacobian of the rescaled forward,
    ``d/dx S_{t,s}(x) = S'_{t,1}(s x)``, so ``derivative`` evaluates the base
    surrogate at ``s x`` with no extra factor, and ``second_derivative`` picks
    up the single chain-rule factor ``s``.
    """

    def __init__(
        self,
        t: float = 0.01,
        normalized: bool = False,
        async_t_factor: float = 1.,
        scale: float = 1.,
    ) -> None:
        """Initialize ScaledSoftStairs parameters.

        Args:
            t: Temperature parameter in (0, 1); values closer to 0 yield
                narrower derivative peaks near quantization boundaries.
            normalized: Whether the backward surrogate uses the normalized
                numerator (see ``derivative``).
            async_t_factor: Multiplier applied to ``t`` in the backward
                derivative only.
            scale: Lattice scale ``s > 0`` (the staircase frequency); ``s = 1``
                is the original SoftStairs.
        """
        super().__init__(t=t, normalized=normalized, async_t_factor=async_t_factor)
        if scale <= 0:
            raise ValueError(f"scale must be positive, got {scale}")
        self.scale = scale

    def derivative(self, x: torch.Tensor) -> torch.Tensor:
        return super().derivative(x if self.scale == 1. else x * self.scale)

    def second_derivative(self, x: torch.Tensor) -> torch.Tensor:
        return self.scale * super().second_derivative(x * self.scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x * self.scale) / self.scale

    def max_derivative_value(self):
        if self.normalized:
            return 1.

        return 2 / self.t - 1


class PowerCodeWarp(nn.Module):
    """Learnable power warp of the quantization code lattice.

    Maps a code-space value ``s`` to

        W(s) = warp_scale * (c + sign(s - c) |s - c|^gamma),

    where ``c = (q_min + q_max) / 2`` is the code-window center. The warp
    has two learnable parameters:

    * ``theta`` sets the exponent through a scaled softplus,
      ``gamma = softplus(theta, beta=ln 2) = ln(1 + 2**theta) / ln 2``,
      so ``gamma > 0`` holds structurally and ``theta = 0`` gives
      ``gamma = 1`` exactly. ``gamma < 1`` fattens the spacing of levels
      near the center relative to the outer levels; ``gamma > 1`` does the
      opposite (the classical companding / gamma-correction shape).
    * ``warp_scale`` (init 1) rescales the whole warped coordinate; it can
      re-normalize the range after the exponent bends it. Note it also
      scales the center itself.

    ``theta = 0`` with ``warp_scale = 1`` is the exact identity, ``W(s) = s``.

    In the quantizer the warp is applied to the *soft* code output after
    clamping and before downscaling, and at deployment the integer code
    ``k`` dequantizes to ``W(k)`` instead of ``k`` — a closed-form,
    LUT-free non-uniform codebook.
    """

    _NORM_CONST = torch.log(torch.scalar_tensor(2.))

    def __init__(
        self,
        n_bits: int,
        q_min: Optional[int] = None,
        q_max: Optional[int] = None,
        theta_shape: Tuple[int, ...] = (),
        theta_init: float = 0.0,
    ) -> None:
        """Initialize the warp.

        Args:
            n_bits: Quantization bit width; used to derive the signed code
                window ``[-2**(n_bits-1), 2**(n_bits-1) - 1]`` when
                ``q_min``/``q_max`` are not given explicitly.
            q_min: Minimum quantized code. Override for non-signed windows
                (e.g. unsigned: ``q_min=0, q_max=2**n_bits - 1``).
            q_max: Maximum quantized code (same defaulting as ``q_min``).
            theta_shape: Broadcast shape of the learnable ``theta`` and
                ``warp_scale`` parameters (e.g. ``(rows,) + (1,) * (ndim - 1)``
                for a per-row warp of an ``ndim``-dimensional weight). Empty
                tuple gives a single per-tensor scalar.
            theta_init: Initial value of ``theta``; ``0.0`` is the identity
                exponent (``gamma = 1``).
        """
        super().__init__()
        if q_min is None:
            q_min = -2 ** (n_bits - 1)
        if q_max is None:
            q_max = 2 ** (n_bits - 1) - 1
        center = (q_min + q_max) / 2.0
        self.register_buffer("center", torch.tensor(center))
        self.theta = nn.Parameter(torch.full(theta_shape, float(theta_init)))
        self.warp_scale = nn.Parameter(torch.full(theta_shape, 1.0))

    @property
    def gamma(self) -> torch.Tensor:
        """The (positive) warp exponent, ``softplus(theta, beta=ln 2)``."""
        return torch.nn.functional.softplus(self.theta, beta=self._NORM_CONST)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """Apply the power warp to code-space values ``s``.

        The warp is evaluated as the additive shift ``W(s) - s`` (times
        ``warp_scale``) rather than round-tripping through ``s - c + c``,
        so at ``theta = 0, warp_scale = 1`` the shift vanishes exactly and
        the map is bit-identical to the identity. The magnitude uses
        ``|s - c|`` so the negative half of the window never sees a
        fractional power of a negative base.

        Args:
            s: Tensor of code-space values (soft or integer codes).

        Returns:
            Warped values with the same shape as ``s``. Bit-exact identity
            at the default parameters.
        """
        gamma = self.gamma
        d = s - self.center
        # Bound the derivative at the center when gamma < 1.
        radius = d.abs().clamp_min(torch.finfo(d.dtype).eps)
        shift = d * torch.expm1((gamma - 1) * radius.log())
        return (s + shift) * self.warp_scale
