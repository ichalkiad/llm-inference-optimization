"""
Scores fake-quantized configurations against the BF16 reference (stages/03_kl_proxy/reference.py).

A configuration is a list of selectors that assign schemes to units; units that no selector names stay BF16. For each
configuration: llmopt.fq.apply, one forward per scoring sequence, the KL lower bound and the flips at the scored
positions, llmopt.fq.restore. Reported per stratum, and as the mean KL weighted by the expected traffic.

Selectors (applied in order; a later one overrides an earlier one):
  {base: all_decoder_nvfp4}                  every unit whose default scheme is nvfp4
  {block: gdn | full_attention | mlp | lm_head, leaf: [in_proj_qkvz, ...], layers: [0, 5] or "0-15",
   units: [L00.gdn.in_proj_ba, ...], scheme: nvfp4 | fp8_channel | fp8_block | bf16}
"""

import collections
import json
import time
from pathlib import Path

import torch

from llmopt.fq import apply as fake_quant
from llmopt.fq import metrics
from llmopt.model import hidden_states, logprobs


def load_reference(folder, record_id):
    from safetensors.torch import load_file
    return load_file(str(Path(folder) / f"{record_id}.safetensors"))


def score_positions(model, hidden, positions, reference):
    """(KL, flip) at the scored positions against a cached reference; positions index into `hidden`."""
    kls, flips = [], []
    for start, logp in logprobs(model, hidden, positions, chunk=1024):
        n = logp.shape[0]
        kl, flip = metrics.kl_topk(reference["topk_ids"][start:start + n].to(logp.device),
                                   reference["topk_logp"][start:start + n].to(logp.device), logp)
        kls.append(kl.cpu())
        flips.append(flip.cpu())
    return torch.cat(kls), torch.cat(flips)


def weighted_mean(strata, weights):
    """The traffic-weighted mean KL over the strata that were scored."""
    used = {s: w for s, w in weights.items() if s in strata}
    return sum(strata[s]["mean"] * w for s, w in used.items()) / sum(used.values()) if used else None


def noise_floor(file, weights):
    """The traffic-weighted noise floor (stages/03_kl_proxy/reference.py noise): the unit in which KL is reported."""
    return weighted_mean(json.loads(Path(file).read_text(encoding="utf-8")), weights)


def _as_set(value):
    return {value} if isinstance(value, str) else set(value or [])


def _layers(spec):
    if spec is None:
        return None
    if isinstance(spec, str) and "-" in spec:
        a, b = (int(x) for x in spec.split("-"))
        return set(range(a, b + 1))
    return {spec} if isinstance(spec, int) else {int(x) for x in spec}


def build_assignment(units, selectors):
    """{unit id: scheme} for the units the selectors name (the others stay BF16, i.e. absent)."""
    assignment = {}
    for selector in selectors:
        if selector.get("base") == "all_decoder_nvfp4":
            assignment.update({u["unit_id"]: "nvfp4" for u in units if u["default_scheme"] == "nvfp4"})
            continue
        if selector.get("base"):
            raise ValueError(f"unknown base {selector['base']}")
        ids, blocks, leaves = (_as_set(selector.get(k)) for k in ("units", "block", "leaf"))
        layers = _layers(selector.get("layers"))
        matched = [u["unit_id"] for u in units
                   if (not ids or u["unit_id"] in ids) and (not blocks or u["block"] in blocks)
                   and (not leaves or u["unit_id"].split(".")[-1] in leaves)
                   and (layers is None or u["layer_idx"] in layers)]
        if not matched:
            raise ValueError(f"selector matches no unit: {selector}")
        assignment.update({uid: selector["scheme"] for uid in matched})
    return {uid: scheme for uid, scheme in assignment.items() if scheme != "bf16"}


class Scorer:
    """Holds the model, the sequences and their references; scores configurations one after another."""

    def __init__(self, model, sequences, records, reference_dir, weights):
        self.model, self.sequences, self.records = model, sequences, records
        self.reference_dir, self.weights = reference_dir, weights
        self.device = next(model.parameters()).device

    def score_current(self, positions_out=None):
        """Scores the model as it is now. positions_out: a dict that receives each record's per-position values."""
        started = time.time()
        kl_by, flip_by = collections.defaultdict(list), collections.defaultdict(list)
        for record in self.records:
            batch, _, _ = self.sequences.inputs(record, self.device)
            reference = load_reference(self.reference_dir, record["id"])
            kl, flip = score_positions(self.model, hidden_states(self.model, batch), reference["positions"].long(),
                                       reference)
            kl_by[record["stratum"]].append(kl)
            flip_by[record["stratum"]].append(flip)
            if positions_out is not None:
                positions_out[f"{record['id']}.kl"] = kl.float().contiguous()
                positions_out[f"{record['id']}.flip"] = flip.to(torch.uint8).contiguous()
        strata = metrics.summarize(kl_by, flip_by)
        return {"strata": strata, "weighted_mean_kl": weighted_mean(strata, self.weights),
                "seconds": round(time.time() - started, 1)}

    def score(self, assignment, act_scales=None, units=None, positions_out=None):
        """Applies a configuration, scores every sequence, and restores the model."""
        fake_quant.apply(self.model, assignment, act_scales=act_scales, units=units)
        try:
            return self.score_current(positions_out)
        finally:
            fake_quant.restore(self.model)
