from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple, Type, Literal


@dataclass(frozen=True)
class QuantizationConfig:
    """Configuration for SoftStairs quantization-aware training."""

    rank: int = 4
    n_bits: int = 32
    # safety_factor: float = 0.7
    normalized: bool = False
    symmetric: bool = False
    # Deprecated: no longer read anywhere (the half-shifted upscale was
    # removed). Kept only so old checkpoints/hparams that carry the key still
    # reconstruct; do not set it in new code.
    per_row: bool = False
    half_shift: bool = False
    target_modules: Optional[Tuple[Type[Any], ...]] = None
    is_lora: bool = False

    type: Literal['naive', 'standard', 'shifted', 'raw_gradient', 'torch'] = 'naive'

    t_scheduler_strategy: str = "constant"
    t_start: float = 0.2
    t_end: float = 0.05
    t_tau: float = 8.0
    n_steps: int = 1000
    t_metric_delta: float = 1e-3
    async_t_factor: float = 1.
    early_power: float = 0.7
    min_majorant: float = 0.01

    # Frequency homotopy: anneal the SoftStairs staircase frequency f_start -> f_end
    # linearly in t between (t_start, f_start) and (t_end, f_end). f=1 recovers the
    # original SoftStairs exactly; disabled by default.
    frequency_homotopy: bool = False
    f_start: float = 2.0
    f_end: float = 1.0
    # Early-finish frequency homotopy (SoftStairsQuantizerV2 only): when
    # frequency_homotopy is enabled and f_end_frac is set, the staircase frequency
    # reaches f_end at this fraction of n_steps (progress-driven, decoupled from t)
    # instead of tracking t to t_end. None keeps the t-coupled FrequencyScheduler.
    f_end_frac: Optional[float] = None

    # Bounded backward gate (SoftStairsQuantizerV2, type='bounded' only): the
    # backward uses the exact Jacobian of the forward capped at d_cap, keeping the
    # near-code gradient (≈ t/2) alive while bounding the lattice-midpoint spikes
    # (≈ 2/t) that grow unboundedly as t -> 0. d_cap_anneal shrinks the cap towards
    # 1 linearly in t; d_cap_smooth uses the soft cap D*cap/(D+cap) instead of a
    # hard clamp.
    d_cap: float = 1.0
    d_cap_anneal: bool = False
    d_cap_smooth: bool = False

    # --- V3 concept prototypes (softstairs_qat/core/soft_stairs_v3.py) ---
    # concept_coef: strength of the concept regularizer (ProxStairs signature
    # loss, AdaRoundResidual h-regularizer); annealed in linearly with training
    # progress. 0 disables the regularizer.
    concept_coef: float = 0.0
    # ConfidenceStairsQuantizer: per-weight freeze thresholds. Theta anneals
    # theta_start -> theta_end over training; weights whose boundary-margin EMA
    # exceeds theta are frozen (their backward gate is multiplied by ~0).
    conf_theta_start: float = 0.05
    conf_theta_end: float = 0.35
    # AdaRoundResidualQuantizer: fraction of training over which the rounding
    # residual h is annealed to zero (deploy consistency requires a -> 0).
    concept_anneal_frac: float = 0.7
    # StagedLatticeQuantizer: staircase-frequency stages of the lattice
    # curriculum (e.g. (4.0, 2.0, 1.0)) with t re-softened at each stage
    # boundary. lattice_fracs: per-stage duration fractions (uniform if None).
    lattice_stages: Optional[Tuple[float, ...]] = None
    lattice_fracs: Optional[Tuple[float, ...]] = None

    # Constant weight-scale factor folded into the stored quantization scale:
    # the weights entering quantization are W' = weight_scale * W, so the
    # init-time code window is occupied up to `weight_scale` (90% by default),
    # leaving headroom near the boundary codes. The stored affine map
    # (code - zero_point) / scale remains the exact inverse for training,
    # evaluation, and deployment alike.
    weight_scale: float = 1.0

    # Clamp the soft staircase output to the training-forward window
    # [q_min - 0.5, q_max + 0.5] (code space) before downscaling in the
    # quantizer hook: the half-code "luft" lets saturated weights keep a
    # gradient signal while they still round to a valid boundary code.
    # Deployment paths (fake_quantize, finalize, error estimates) clamp to
    # the exact [q_min, q_max] window, matching round(clamp(W)) at deploy.
    clamp_codes: bool = True

    # Recalculate the scale and zero-point of every quantized parameter from
    # its current values on each quantizer step(), so the code window tracks
    # the weights as they drift during training. Disabled by default: the
    # scale is computed once at initialization.
    recalc_scale_each_step: bool = False

    # Moving-average scale tracking (SoftStairsQuantizer only), mirroring
    # torch.ao.quantization.observer.MovingAverageMinMaxObserver:
    # running_min / running_max are updated on each quantizer.step() after
    # optimizer.step() as
    #   x = (1 - averaging_constant) * x + averaging_constant * current
    # (first observation initializes the running stats exactly), and the
    # stored scale / zero-point are recomputed from them. Disabled by default
    # so existing checkpoints and logs keep their init-time scale behaviour;
    # enable it for QAT that must track weight drift without re-deriving the
    # window from a single (possibly outlier-heavy) min/max.
    moving_average: bool = False
    averaging_constant: float = 0.01
    # Learnable power warp of the code lattice (PowerCodeWarp): after
    # clamping and before downscaling, soft codes s are mapped through
    #   W(s) = warp_scale * (c + sign(s - c) |s - c|^gamma),
    #   c = (q_min + q_max) / 2,  gamma = softplus(theta, beta=ln 2),
    # a classical companding shape: gamma < 1 fattens the spacing of levels
    # near the center, gamma > 1 compresses it; warp_scale (learnable, init 1)
    # re-normalizes the warped range. theta = 0 (gamma = 1) with warp_scale = 1
    # is the exact identity, so the default is bit-identical to the unwarped
    # quantizer. At deployment the integer code k dequantizes to W(k) instead
    # of k (fake_quantize and finalize apply the warp to the rounded codes).
    # The theta/warp_scale parameters are registered per quantized weight
    # (optionally per output row) and optimized by the user's optimizer like
    # any other parameter.
    code_warp: bool = False
    code_warp_per_row: bool = False
    code_warp_theta_init: float = 0.0

    # Offload tensors saved by the quantization function to host memory.
    offload_quantizer_inputs: bool = False
