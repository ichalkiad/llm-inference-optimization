"""
Exact numerics of the weight and activation formats: NVFP4 (W4A4) and FP8 (per channel, per 128 x 128 block).

The operations, their order and their dtypes are those of llm-compressor 0.14.0 with compressed-tensors 0.19.0, so the
results are bit-identical (tests/test_formats.py). Plain torch, on CPU or GPU.

Conventions: an NVFP4 "global scale" GS is 448 * 6 / amax, block scales are FP8 E4M3 values, and a value is dequantized
as q * (s / GS). Statistics (amax) are taken in the tensor's own dtype, as llm-compressor's min/max observer does, and
the global scale is computed in that dtype before it is stored as FP32. A block scale that rounds to zero is replaced by
0.125 (compressed-tensors' FP8 epsilon); its values then quantize to zero.
"""

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
FP8 = torch.float8_e4m3fn
FP8_EPS = 0.125
NVFP4_GROUP = 16
FP8_BLOCK = 128


# --- element casts --------------------------------------------------------------------------

def cast_to_fp4(x):
    """Round to the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6} with ties to even, as compressed-tensors' cast_to_fp4."""
    a = x.abs()
    q = torch.where(a <= 0.25, 0.0,
        torch.where(a < 0.75, 0.5,
        torch.where(a <= 1.25, 1.0,
        torch.where(a < 1.75, 1.5,
        torch.where(a <= 2.5, 2.0,
        torch.where(a < 3.5, 3.0,
        torch.where(a <= 5.0, 4.0, 6.0)))))))
    return (q * torch.sign(x)).to(x.dtype)


def round_fp8(x):
    """Clamp to +-448 and round to FP8 E4M3 (round to nearest even), keeping the dtype."""
    return torch.clamp(x, -FP8_MAX, FP8_MAX).to(FP8).to(x.dtype)


# --- NVFP4 ------------------------------------------------------------------------------------

def nvfp4_global_scale(amax):
    """GS = 448 * 6 / amax, computed in amax's dtype (llm-compressor's statistics dtype), returned as FP32 [1]."""
    amax = torch.as_tensor(amax).reshape(1)
    amax = torch.clamp(amax, min=torch.finfo(amax.dtype).tiny)
    gs = (FP8_MAX * FP4_MAX) / amax
    gs = torch.nan_to_num(gs, nan=1.0, posinf=1.0, neginf=1.0)
    return gs.to(torch.float32)


def nvfp4_block_scales(x_groups, gs):
    """FP8-rounded block scales (FP32 values) for x reshaped to [..., groups, 16]."""
    amax = x_groups.abs().amax(dim=-1)              # in x's dtype
    scale = amax / (FP4_MAX * torch.ones((), dtype=amax.dtype, device=amax.device))
    scale = gs.to(amax.device) * scale              # promotes to FP32
    scale = round_fp8(scale)
    return torch.where(scale == 0, torch.tensor(FP8_EPS, dtype=scale.dtype, device=scale.device), scale)


def nvfp4_qdq(x, gs, group=NVFP4_GROUP):
    """Quantize-dequantize along the last dimension in blocks of 16 with global scale gs; returns x's dtype."""
    k = x.shape[-1]
    if k % group:
        raise ValueError(f"last dimension {k} is not a multiple of {group}")
    groups = x.unflatten(-1, (k // group, group))
    scale = nvfp4_block_scales(groups, gs)
    effective = (scale / gs.to(scale.device)).unsqueeze(-1)          # FP32
    q = cast_to_fp4(torch.clamp(groups / effective, -FP4_MAX, FP4_MAX))
    return (q * effective).to(x.dtype).flatten(-2)


def nvfp4_weight_global_scale(weights):
    """One global scale for the members of a fused unit, from the largest |w| over all of them (vLLM's fusion)."""
    amax = torch.stack([w.abs().amax() for w in weights]).amax()
    return nvfp4_global_scale(amax)


# --- FP8 --------------------------------------------------------------------------------------

def _fp8_scale(amax):
    scale = amax / (FP8_MAX * torch.ones((), dtype=amax.dtype, device=amax.device))
    eps = torch.finfo(scale.dtype).eps
    return torch.where(scale == 0, torch.tensor(eps, dtype=scale.dtype, device=scale.device), scale)


def _fp8_qdq_with(x, scale):
    q = round_fp8(x / scale)
    return (q * scale).to(x.dtype)


def fp8_channel_qdq(w):
    """FP8 weights, one scale per output channel (llm-compressor FP8_DYNAMIC weights): amax_row / 448."""
    return _fp8_qdq_with(w, _fp8_scale(w.abs().amax(dim=-1, keepdim=True)))


def fp8_token_qdq(x):
    """FP8 activations, one dynamic scale per token (FP8_DYNAMIC input activations)."""
    return _fp8_qdq_with(x, _fp8_scale(x.abs().amax(dim=-1, keepdim=True)))


def fp8_block_qdq(w, block=FP8_BLOCK):
    """FP8 weights, one scale per 128 x 128 tile (FP8_BLOCK weights); the last tiles may be partial."""
    n, k = w.shape
    pad_n, pad_k = (-n) % block, (-k) % block
    padded = torch.nn.functional.pad(w, (0, pad_k, 0, pad_n)) if pad_n or pad_k else w
    tiles = padded.unflatten(0, (padded.shape[0] // block, block)).unflatten(-1, (padded.shape[1] // block, block))
    amax = tiles.abs().amax(dim=(1, 3), keepdim=True)
    out = _fp8_qdq_with(tiles, _fp8_scale(amax))
    return out.flatten(2, 3).flatten(0, 1)[:n, :k].contiguous()


def fp8_group_qdq(x, group=FP8_BLOCK):
    """FP8 activations, one dynamic scale per token per 128-channel group (FP8_BLOCK input activations)."""
    k = x.shape[-1]
    if k % group:
        raise ValueError(f"last dimension {k} is not a multiple of {group}")
    groups = x.unflatten(-1, (k // group, group))
    return _fp8_qdq_with(groups, _fp8_scale(groups.abs().amax(dim=-1, keepdim=True))).flatten(-2)


SCHEMES = ("bf16", "nvfp4", "fp8_channel", "fp8_block")
