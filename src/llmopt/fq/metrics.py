"""
KL divergence to the BF16 reference over its cached top-128 tokens plus one "rest" bucket, and the flip rate.

At each scored position, with K the cached ids, p the cached (normalized) probabilities and q the evaluated model's:
    p_rest = max(1 - sum_K p, 1e-12);  q_rest = max(1 - sum_K q, 1e-12)
    KL     = sum_K p (log p - log q) + p_rest (log p_rest - log q_rest)
    flip   = argmax(q) != topk_ids[:, 0]
Merging the tail can only lower KL, so this is a lower bound on the true KL; it is tight when p_rest is small.
"""

import math

import torch

TOPK = 128
REST_FLOOR = 1e-12


def kl_topk(ref_ids, ref_logp, model_logp):
    """
    ref_ids [T, K] int, ref_logp [T, K] float32 (normalized log-probabilities of the reference), model_logp [T, V]
    float32 log_softmax of the evaluated model at the same positions. Returns (kl [T], flip [T] bool).
    """
    ref_logp = ref_logp.float()
    q_logp = model_logp.float().gather(-1, ref_ids.long())
    p = ref_logp.exp()
    p_rest = torch.clamp(1 - p.sum(-1), min=REST_FLOOR)
    q_rest = torch.clamp(1 - q_logp.exp().sum(-1), min=REST_FLOOR)
    kl = (p * (ref_logp - q_logp)).sum(-1) + p_rest * (p_rest.log() - q_rest.log())
    flip = model_logp.argmax(-1) != ref_ids[:, 0]
    return kl, flip


def kl_topk_sparse(ref_ids, ref_logp, model_ids, model_logp):
    """
    The engine-gap variant: the evaluated model returns only its own top-k (vLLM prompt_logprobs). The sum
    runs over K' = K intersected with the returned ids; the reference's other ids fold into the rest bucket. Still a
    lower bound. Shapes: ref [T, K], model [T, K2]. Returns (kl [T], flip [T]).
    """
    ref_logp = ref_logp.float()
    match = ref_ids.unsqueeze(-1) == model_ids.unsqueeze(-2)                       # [T, K, K2]
    present = match.any(-1)                                                         # [T, K]
    q_logp = torch.where(present, (match.float() * model_logp.float().unsqueeze(-2)).sum(-1), torch.zeros_like(ref_logp))
    p = ref_logp.exp()
    p_in = torch.where(present, p, torch.zeros_like(p))
    p_rest = torch.clamp(1 - p_in.sum(-1), min=REST_FLOOR)
    q_rest = torch.clamp(1 - torch.where(present, q_logp.exp(), torch.zeros_like(p)).sum(-1), min=REST_FLOOR)
    terms = torch.where(present, p * (ref_logp - q_logp), torch.zeros_like(p))
    kl = terms.sum(-1) + p_rest * (p_rest.log() - q_rest.log())
    flip = model_ids[:, 0] != ref_ids[:, 0]
    return kl, flip


def summarize(kl_by_stratum, flip_by_stratum):
    """{stratum: {"mean", "p99", "flip_rate", "positions"}} from per-position values (lists of tensors)."""
    out = {}
    for stratum, chunks in kl_by_stratum.items():
        kl = torch.cat([c.float().flatten() for c in chunks])
        flips = torch.cat([f.flatten() for f in flip_by_stratum[stratum]])
        out[stratum] = {"mean": float(kl.mean()), "p99": float(torch.quantile(kl, 0.99)) if kl.numel() else math.nan,
                        "flip_rate": float(flips.float().mean()), "positions": int(kl.numel())}
    return out
