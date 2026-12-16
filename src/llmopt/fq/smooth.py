"""
Per-channel smoothing in the style of SmoothQuant, with the strength searched separately at every point.

A per-channel factor s moves between a producer and its consumers: the producer's output channel j is divided by s_j
and every consumer's input column j multiplied by s_j, so the BF16 function is unchanged (up to BF16 rounding of the
folded weights) while the consumers' NVFP4 W4A4 inputs and weights change.

Mappings (o_proj and out_proj are not smoothed):
  input_layernorm (full-attention layers)  -> q_proj, k_proj, v_proj
  input_layernorm (GDN layers)             -> in_proj_qkv, in_proj_z (NVFP4), and in_proj_a, in_proj_b (BF16, scaled
                                              too so the function is kept; not in the objective)
  post_attention_layernorm                 -> gate_proj, up_proj
  up_proj (output rows)                    -> down_proj

Per mapping (search):
1. s_j = amax_x_j^alpha / amax_w_j^(1 - alpha), normalized to unit geometric mean. amax_x: the per-channel maximum of
   the consumers' input over the calibration set (stages/04_diagnosis/activation_stats.py); amax_w: the
   per-input-channel maximum of |W| over the quantized consumers.
2. alpha in {0, 0.1, ..., 1.0}, plus no smoothing (s = 1): the search can leave a mapping alone where every alpha makes
   the error worse. The choice minimizes the consumers' summed output squared error under NVFP4 W4A4 fake quantization
   on calibration activations, against the BF16 output:
   sum over consumers of ||Q_a(X / s) Q_w(W diag(s))^T - X W^T||^2.
3. Fold (fold()): offset norm (x * (1 + w)): w' = (1 + w) / s - 1; consumers W[:, j] *= s_j; up_proj W[j, :] /= s_j and
   down_proj W[:, j] *= s_j. Computed in FP32, rounded to the weight dtype once.
"""

import math

import torch

from llmopt.fq import formats

ALPHAS = [round(0.1 * k, 1) for k in range(11)]
EPS = 1e-8


def mappings(model):
    """Per decoder layer, the mappings that apply: dicts with layer, kind, site (the input site), producer (module
    name), consumers (quantized Linears), extra (BF16 Linears scaled with them)."""
    layers = model.model.language_model.layers
    types = model.config.text_config.layer_types
    base = "model.language_model.layers"
    out = []
    for i, kind in enumerate(types):
        p = f"{base}.{i}"
        if kind == "full_attention":
            out.append({"layer": i, "kind": "attn_in", "site": f"L{i:02d}.attn_in", "producer": f"{p}.input_layernorm",
                        "consumers": [f"{p}.self_attn.{n}" for n in ("q_proj", "k_proj", "v_proj")], "extra": []})
        else:
            out.append({"layer": i, "kind": "gdn_in", "site": f"L{i:02d}.gdn_in", "producer": f"{p}.input_layernorm",
                        "consumers": [f"{p}.linear_attn.{n}" for n in ("in_proj_qkv", "in_proj_z")],
                        "extra": [f"{p}.linear_attn.{n}" for n in ("in_proj_a", "in_proj_b")]})
        out.append({"layer": i, "kind": "mlp_in", "site": f"L{i:02d}.mlp_in", "producer": f"{p}.post_attention_layernorm",
                    "consumers": [f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"], "extra": []})
        out.append({"layer": i, "kind": "mlp_down_in", "site": f"L{i:02d}.mlp_down_in", "producer": f"{p}.mlp.up_proj",
                    "consumers": [f"{p}.mlp.down_proj"], "extra": []})
        assert len(layers) == len(types)
    return out


def scales(amax_x, amax_w, alpha):
    """s = amax_x^alpha / amax_w^(1 - alpha), unit geometric mean (FP32). alpha None: no smoothing (ones)."""
    if alpha is None:
        return torch.ones_like(amax_x, dtype=torch.float32)
    ax = amax_x.float().clamp_min(EPS)
    aw = amax_w.float().clamp_min(EPS)
    s = ax.pow(alpha) / aw.pow(1.0 - alpha)
    return s / torch.exp(torch.log(s).mean())


def weight_amax(weights):
    """Per input channel, max |W| over the consumers."""
    return torch.stack([w.abs().amax(dim=0).float() for w in weights]).amax(dim=0)


def output_error(x, weights, amax_x, s):
    """Summed squared error of the consumers' outputs under NVFP4 W4A4 with smoothing s, against BF16 without it.
    x: [T, K] calibration inputs (the unsmoothed model's), weights: [N_i, K] BF16, amax_x: [K] (FP32)."""
    s = s.to(x.device)
    xs = (x.float() / s).to(x.dtype)
    gs_a = formats.nvfp4_global_scale((amax_x.to(x.device).float() / s).amax().to(x.dtype))
    xq = formats.nvfp4_qdq(xs, gs_a)
    ws = [(w.float() * s).to(w.dtype) for w in weights]
    gs_w = formats.nvfp4_weight_global_scale(ws)
    total = 0.0
    for w, w_s in zip(weights, ws):
        reference = x @ w.T
        quantized = xq @ formats.nvfp4_qdq(w_s, gs_w).T
        total += float((quantized.float() - reference.float()).pow(2).sum())
    return total


def search(x, weights, amax_x, alphas=ALPHAS):
    """Every candidate's error (alpha, and None = no smoothing); returns (best alpha or None, best s, errors)."""
    amax_w = weight_amax(weights)
    errors = {}
    for alpha in [None] + list(alphas):
        errors[alpha] = output_error(x, weights, amax_x, scales(amax_x, amax_w, alpha))
    best = min(errors, key=lambda a: (errors[a], -1 if a is None else a))
    return best, scales(amax_x, amax_w, best), errors


@torch.no_grad()
def fold(model, mapping, s):
    """Apply s to the model in place (module docstring, step 3)."""
    modules = dict(model.named_modules())
    producer = modules[mapping["producer"]]
    s = s.float()
    if mapping["kind"] == "mlp_down_in":                       # up_proj rows
        w = producer.weight
        w.copy_((w.float() / s.to(w.device).unsqueeze(1)).to(w.dtype))
    else:                                                      # offset RMSNorm: x_hat * (1 + w)
        if type(producer).__name__ != "Qwen3_5RMSNorm":
            raise TypeError(f"{mapping['producer']}: expected an offset RMSNorm, got {type(producer).__name__}")
        w = producer.weight
        w.copy_(((1.0 + w.float()) / s.to(w.device) - 1.0).to(w.dtype))
    for name in mapping["consumers"] + mapping["extra"]:
        w = modules[name].weight
        w.copy_((w.float() * s.to(w.device).unsqueeze(0)).to(w.dtype))


def smoothed_act_amax(amax_x, s):
    """The consumers' input maximum after smoothing (per tensor): what llm-compressor will calibrate."""
    return float((amax_x.float() / s.float().to(amax_x.device)).amax())


def geometric_spread(s):
    """max / min of s, for the report."""
    return float(s.max() / s.min()) if s.numel() else math.nan
