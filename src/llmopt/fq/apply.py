"""
Fake quantization inside a BF16 Hugging Face model: any unit can be switched to NVFP4 or FP8 in seconds and restored
exactly, so configurations can be scored against the BF16 reference without building checkpoints.

  state = apply(model, {"L00.mlp.gate_up_proj": "nvfp4", ...}, act_scales={"L00.mlp_in": 12.5, ...})
  restore(model)
  info = dequantize_checkpoint(model, "/path/to/compressed-tensors/checkpoint")   # real weights, exact

Weights are replaced by their quantize-dequantized BF16 values (llmopt.fq.formats; bit-identical to llm-compressor) and
the originals kept on CPU. Activations are fake-quantized by a forward pre-hook on each member Linear: NVFP4 uses a
static global scale per input site (from calibration) and dynamic block scales; FP8 is dynamic. Members of a fused unit
share one NVFP4 weight global scale (from the largest |w| over the members), as vLLM requires.
The modules on one input site quantize their shared input once; the result is dropped after its last reader, and
quantize-dequantize runs in chunks of ROWS rows (bit-identical), so a 32K-token pass fits beside the model.
"""

import json
import struct
from pathlib import Path

import torch

from llmopt.fq import formats
from llmopt.fq.units import units_for_model

_STATE = "_fq_state"


def _modules(model, unit):
    return [(name, model.get_submodule(name)) for name in unit["members"]]


ROWS = 8192   # quantize-dequantize in chunks of rows (tokens, or weight output channels) to bound temporaries


def _by_rows(fn, x, *args, rows=None):
    """fn applied to row chunks of x (2D view over the last dimension). Bit-identical to fn(x) for the row-wise
    formats here: NVFP4 blocks and FP8 token/group/channel scales lie within a row, and FP8 128x128 tiles within a
    chunk (rows is a multiple of 128)."""
    rows = rows or ROWS
    if fn is formats.fp8_block_qdq and rows % formats.FP8_BLOCK:
        raise ValueError(f"FP8 block chunks need a multiple of {formats.FP8_BLOCK} rows, not {rows}")
    flat = x.reshape(-1, x.shape[-1])
    if flat.shape[0] <= rows:
        return fn(x, *args)
    out = torch.empty_like(flat)
    for start in range(0, flat.shape[0], rows):
        out[start:start + rows] = fn(flat[start:start + rows], *args)
    return out.reshape(x.shape)


def _activation_hook(scheme, gs, cache):
    def hook(module, args):
        x = args[0]
        key = (x.data_ptr(), x._version, tuple(x.shape))
        if cache.get("key") != key:   # the modules on an input site read the same input: quantize it once
            if scheme == "nvfp4":
                out = _by_rows(formats.nvfp4_qdq, x, gs.to(x.device))
            elif scheme == "fp8_channel":
                out = _by_rows(formats.fp8_token_qdq, x)
            else:
                out = _by_rows(formats.fp8_group_qdq, x)
            cache.update(key=key, out=out, left=cache["readers"])
        out = cache["out"]
        cache["left"] -= 1
        if cache["left"] <= 0:   # every reader has it: release, or each layer's site would hold its input all pass
            cache.pop("key")
            cache.pop("out")
        return (out, *args[1:])
    return hook


def apply(model, assignment, act_scales=None, shared_global_groups=None, units=None, quantize_weights=True,
          act_global_scales=None):
    """
    Switch units to fake-quantized schemes. assignment: {unit_id: "bf16" | "nvfp4" | "fp8_channel" | "fp8_block"}.
    act_scales: {input_site: static amax} for NVFP4 activations (from calibration); act_global_scales: {input_site: GS} instead
    (as stored in a checkpoint). shared_global_groups: lists of unit ids whose NVFP4 weights share one global scale
    across units (default: one per unit). quantize_weights=False keeps the weights as they are (after
    dequantize_checkpoint). Returns the state; restore(model) undoes everything.
    """
    previous = getattr(model, _STATE, None)
    if previous is not None:
        if quantize_weights:
            restore(model)
            previous = None
        else:   # keep the weights in place (dequantize_checkpoint's) and their BF16 originals for restore()
            for handle in previous["hooks"]:
                handle.remove()
    units = {u["unit_id"]: u for u in (units or units_for_model(model))}
    unknown = set(assignment) - set(units)
    if unknown:
        raise KeyError(f"unknown units: {sorted(unknown)[:5]}")
    for uid, scheme in assignment.items():
        if scheme not in formats.SCHEMES:
            raise ValueError(f"{uid}: unknown scheme {scheme}")
    caches = {}   # per (input site, scheme): the quantized input while its readers still need it
    state = {"originals": dict(previous["originals"]) if previous else {}, "hooks": [], "assignment": dict(assignment),
             "global_scales": {}, "act_caches": caches}
    setattr(model, _STATE, state)
    groups = {uid: [uid] for uid in assignment}
    for group in shared_global_groups or []:
        for uid in group:
            groups[uid] = list(group)
    with torch.no_grad():
        for uid, scheme in assignment.items():
            if scheme == "bf16":
                continue
            unit = units[uid]
            members = _modules(model, unit)
            if quantize_weights:
                if scheme == "nvfp4":
                    shared = [w for g in groups[uid] for _, m in _modules(model, units[g]) for w in [m.weight.data]]
                    gs = formats.nvfp4_weight_global_scale(shared)
                    state["global_scales"][uid] = float(gs)
                for name, module in members:
                    state["originals"][name] = module.weight.data.to("cpu", copy=True)
                    w = module.weight.data
                    if scheme == "nvfp4":
                        module.weight.data = _by_rows(formats.nvfp4_qdq, w, gs.to(w.device))
                    elif scheme == "fp8_channel":
                        module.weight.data = _by_rows(formats.fp8_channel_qdq, w)
                    else:
                        module.weight.data = _by_rows(formats.fp8_block_qdq, w)
            site = unit["input_site"]
            act_gs = None
            if scheme == "nvfp4":
                if act_global_scales and site in act_global_scales:
                    act_gs = torch.tensor([float(act_global_scales[site])], dtype=torch.float32)
                elif act_scales and site in act_scales:
                    act_gs = formats.nvfp4_global_scale(torch.tensor(float(act_scales[site]), dtype=torch.bfloat16))
                else:
                    raise KeyError(f"{uid}: no static activation scale for input site {site}")
            cache = caches.setdefault((site, scheme), {"readers": 0})
            for _, module in members:
                cache["readers"] += 1
                state["hooks"].append(module.register_forward_pre_hook(_activation_hook(scheme, act_gs, cache)))
    return state


def restore(model):
    """Put back the original weights (bitwise) and remove the activation hooks."""
    state = getattr(model, _STATE, None)
    if state is None:
        return
    with torch.no_grad():
        for name, original in state["originals"].items():
            module = model.get_submodule(name)
            module.weight.data = original.to(module.weight.device)
    for handle in state["hooks"]:
        handle.remove()
    setattr(model, _STATE, None)


# --- real checkpoints ---------------------------------------------------------------------------

def _headers(path):
    path = Path(path)
    index = path / "model.safetensors.index.json"
    files = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    names = {}
    for file in files:
        with open(path / file, "rb") as handle:
            size = struct.unpack("<Q", handle.read(8))[0]
            header = json.loads(handle.read(size))
        names.update({k: file for k in header if k != "__metadata__"})
    return names


def _candidates(module):
    """The module's tensor prefix in the checkpoint: composite naming, or a text-only checkpoint's naming."""
    yield module
    if module.startswith("model.language_model."):
        yield "model." + module[len("model.language_model."):]


E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def unpack_fp4(packed, n, k):
    """uint8 [N, K/2] -> float32 [N, K]; the low nibble holds the first element (compressed-tensors' layout)."""
    low = (packed & 0x0F).long()
    high = (packed >> 4).long()
    codes = torch.stack([low, high], dim=-1).reshape(n, -1)[:, :k]
    return E2M1[codes]


def dequantize_nvfp4(packed, scale, global_scale, n, k, dtype=torch.bfloat16):
    q = unpack_fp4(packed, n, k)
    effective = scale.to(torch.float32) / global_scale.to(torch.float32).reshape(1)
    return (q.unflatten(-1, (k // formats.NVFP4_GROUP, formats.NVFP4_GROUP)) * effective.unsqueeze(-1)).flatten(-2).to(dtype)


def dequantize_fp8(weight, scale, dtype=torch.bfloat16):
    n, k = weight.shape
    w = weight.to(torch.float32)
    s = scale.to(torch.float32)
    if s.numel() == 1 or s.shape == (n, 1):                     # per tensor / per channel
        return (w * s.reshape(-1, 1) if s.numel() > 1 else w * s).to(dtype)
    bn, bk = -(-n // s.shape[0]), -(-k // s.shape[1])            # block scales [N/128, K/128]
    s = s.repeat_interleave(bn, 0)[:n].repeat_interleave(bk, 1)[:, :k]
    return (w * s).to(dtype)


def dequantize_checkpoint(model, ckpt_path, units=None):
    """
    Load a compressed-tensors checkpoint's quantized weights into the BF16 model as their exact dequantized values
    (NVFP4: q * s / GS; FP8: q * s), keeping the originals for restore(). Returns {"assignment": {unit: scheme},
    "act_global_scales": {input site: GS}} for apply(..., quantize_weights=False, act_global_scales=...).
    """
    from safetensors import safe_open
    if getattr(model, _STATE, None) is not None:
        restore(model)
    path = Path(ckpt_path)
    names = _headers(path)
    units = units or units_for_model(model)
    state = {"originals": {}, "hooks": [], "assignment": {}, "global_scales": {}}
    setattr(model, _STATE, state)
    assignment, act_gs, handles = {}, {}, {}

    def tensor(name):
        file = names[name]
        if file not in handles:
            handles[file] = safe_open(str(path / file), framework="pt")
        return handles[file].get_tensor(name)

    with torch.no_grad():
        for unit in units:
            schemes = set()
            for name, module in _modules(model, unit):
                prefix = next((p for p in _candidates(name) if f"{p}.weight_packed" in names or f"{p}.weight" in names), None)
                if prefix is None:
                    raise KeyError(f"{name}: not in {path}")
                n, k = module.weight.shape
                if f"{prefix}.weight_packed" in names:
                    w = dequantize_nvfp4(tensor(f"{prefix}.weight_packed"), tensor(f"{prefix}.weight_scale"),
                                         tensor(f"{prefix}.weight_global_scale"), n, k)
                    schemes.add("nvfp4")
                    if f"{prefix}.input_global_scale" in names:
                        act_gs.setdefault(unit["input_site"], []).append(float(tensor(f"{prefix}.input_global_scale")))
                else:
                    raw = tensor(f"{prefix}.weight")
                    if raw.dtype == torch.float8_e4m3fn:
                        scale = tensor(f"{prefix}.weight_scale")
                        w = dequantize_fp8(raw, scale)
                        schemes.add("fp8_block" if scale.shape[-1] > 1 else "fp8_channel")
                    else:
                        w = raw.to(torch.bfloat16)
                        schemes.add("bf16")
                state["originals"][name] = module.weight.data.to("cpu", copy=True)
                module.weight.data = w.to(module.weight.device, module.weight.dtype)
            if len(schemes) != 1:
                raise ValueError(f"{unit['unit_id']}: members in different formats {schemes}")
            assignment[unit["unit_id"]] = schemes.pop()
    # vLLM uses one input global scale per fused GEMM: the maximum over the members
    act_global_scales = {site: max(values) for site, values in act_gs.items()}
    return {"assignment": assignment, "act_global_scales": act_global_scales}
