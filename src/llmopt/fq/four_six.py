"""
Four Over Six (4/6) weight scales for NVFP4 (Cook et al., arXiv 2512.02010; reference implementation:
github.com/mit-han-lab/fouroversix).

NVFP4 stores q * s / GS with q on the FP4 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}. Near a block's maximum the grid is
sparse (4, then 6), so values around 5 carry large rounding error. For each 16-element weight block, 4/6 quantizes
twice, mapping the block maximum to 6 (standard) and to 4, and keeps the candidate with the lower squared error
against the original block (the paper's MSE rule).

Global scale: GS = 256 * 6 / amax instead of 448 * 6 / amax. A block scaled to 4 then needs at most
256 * 6 / 4 = 384 <= 448 in E4M3, so no block scale is clamped. The stored format and the dequantization are NVFP4's,
unchanged: the serving kernels run it as it is.

Weights only: activation block scales are computed by the serving kernel at run time. Numerics follow llmopt.fq.formats:
amax in the weight's dtype, scale = amax / M, times GS, rounded to E4M3; a zero scale becomes 0.125.
"""

import torch

from llmopt.fq import formats

SCALE_MAX_46 = 256.0
E2M1_CODES = {0.0: 0, 0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def global_scale(amax, scale_max=SCALE_MAX_46):
    """GS = scale_max * 6 / amax in amax's dtype, as FP32 [1] (scale_max 448: compressed-tensors' NVFP4)."""
    amax = torch.as_tensor(amax).reshape(1)
    amax = torch.clamp(amax, min=torch.finfo(amax.dtype).tiny)
    gs = (scale_max * formats.FP4_MAX) / amax
    return torch.nan_to_num(gs, nan=1.0, posinf=1.0, neginf=1.0).to(torch.float32)


def group_global_scale(weights, scale_max=SCALE_MAX_46):
    """One global scale for the members of a fused unit (vLLM's fusion): from the largest |w| over all of them."""
    return global_scale(torch.stack([w.abs().amax() for w in weights]).amax(), scale_max)


def _candidate(groups, gs, bound):
    amax = groups.abs().amax(dim=-1)
    scale = amax / (bound * torch.ones((), dtype=amax.dtype, device=amax.device))
    scale = formats.round_fp8(gs.to(amax.device) * scale)
    scale = torch.where(scale == 0, torch.tensor(formats.FP8_EPS, dtype=scale.dtype, device=scale.device), scale)
    effective = (scale / gs.to(scale.device)).unsqueeze(-1)
    q = formats.cast_to_fp4(torch.clamp(groups / effective, -formats.FP4_MAX, formats.FP4_MAX))
    error = (q.float() * effective - groups.float()).pow(2).sum(dim=-1)
    return q, scale, error


def quantize(w, gs, rule="mse"):
    """w [N, K] -> (q [N, K] FP4 grid values in w's dtype, block scales [N, K/16] FP32 values on the E4M3 grid,
    chose_four [N, K/16] bool). rule: "mse" (4/6), "static_6" (standard NVFP4), "static_4"."""
    n, k = w.shape
    groups = w.unflatten(-1, (k // formats.NVFP4_GROUP, formats.NVFP4_GROUP))
    q6, s6, e6 = _candidate(groups, gs, formats.FP4_MAX)
    if rule == "static_6":
        return q6.flatten(-2), s6, torch.zeros_like(e6, dtype=torch.bool)
    q4, s4, e4 = _candidate(groups, gs, 4.0)
    four = torch.ones_like(e4, dtype=torch.bool) if rule == "static_4" else e4 < e6
    q = torch.where(four.unsqueeze(-1), q4, q6)
    return q.flatten(-2), torch.where(four, s4, s6), four


def dequantize(q, scale, gs, dtype=torch.bfloat16):
    n, k = q.shape
    effective = (scale.float() / gs.float()).unsqueeze(-1)
    return (q.float().unflatten(-1, (k // formats.NVFP4_GROUP, formats.NVFP4_GROUP)) * effective).flatten(-2).to(dtype)


def pack(q):
    """FP4 grid values [N, K] -> uint8 [N, K/2] in compressed-tensors' layout (low nibble first; code = magnitude index
    + 8 for a negative sign, as fq.apply.unpack_fp4 reads it)."""
    magnitude = q.float().abs()
    index = torch.zeros_like(magnitude, dtype=torch.uint8)
    for value, code in E2M1_CODES.items():
        index = torch.where(magnitude == value, torch.tensor(code, dtype=torch.uint8, device=q.device), index)
    sign = torch.signbit(q.float()).to(torch.uint8) << 3
    codes = index | sign
    pairs = codes.unflatten(-1, (q.shape[-1] // 2, 2))
    return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
