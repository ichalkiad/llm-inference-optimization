"""
Activation statistics over the calibration records, split by modality, and the static NVFP4 activation scales.

  python stages/04_diagnosis/activation_stats.py

At the input of every unit (units that read the same tensor share one input site), positions are split into text in
text-only records (T), image positions (I) and text in image records (TI). Per class: the largest |x|, its 99.9th
percentile, and how much of the energy the 32 largest channels hold. A site is flagged when images and text differ
enough that one static scale may not serve both: amax_I / amax_T above --ratio, or the top-32 share off by --share.

A prompt prefix that several records repeat is counted once (llmopt.model.repeated_prefix_tokens).
Writes <results>/activations/: act_scales.json (per site: the largest |x| and the global scale that fake quantization
and stages/09_build use), act_stats.json, act_channels.safetensors (per channel; stages/05 smoothing). GPU,
quantization image.
"""

import argparse
import collections
import json
import math
from pathlib import Path

import torch

from llmopt import config, model as hf
from llmopt.data import read_records
from llmopt.checkpoint import input_global_scale
from llmopt.fq.units import units_for_model

CLASSES = ("T", "I", "TI")
LOG2_MIN, LOG2_MAX, BINS = -40.0, 24.0, 2048        # histogram of log2 |x|, for the 99.9th percentile


class SiteStats:
    def __init__(self, channels, device):
        self.sum_sq = {c: torch.zeros(channels, dtype=torch.float64, device=device) for c in CLASSES}
        self.amax = {c: torch.zeros(channels, device=device) for c in CLASSES}
        self.histogram = {c: torch.zeros(BINS, dtype=torch.float64, device=device) for c in CLASSES}
        self.count, self.largest = collections.Counter(), (0.0, None)

    def update(self, x, masks, stratum):
        x = x.float()
        for cls, mask in masks.items():
            rows = x[mask]
            if not rows.numel():
                continue
            self.sum_sq[cls] += (rows.double() ** 2).sum(0)
            self.amax[cls] = torch.maximum(self.amax[cls], rows.abs().amax(0))
            self.count[cls] += rows.shape[0]
            logs = torch.log2(rows.abs().clamp_min(2.0 ** LOG2_MIN))
            self.histogram[cls] += torch.histc(logs, bins=BINS, min=LOG2_MIN, max=LOG2_MAX).double()
            self.largest = max(self.largest, (float(rows.abs().max()), stratum), key=lambda v: v[0])

    def summary(self, cls):
        if not self.count[cls]:
            return None
        energy = float(self.sum_sq[cls].sum())
        top = float(self.sum_sq[cls].topk(min(32, self.sum_sq[cls].numel())).values.sum())
        cumulative = self.histogram[cls].cpu().cumsum(0) / float(self.histogram[cls].sum())
        k = int(torch.searchsorted(cumulative, torch.tensor(0.999, dtype=torch.float64)))
        return {"positions": self.count[cls], "amax": float(self.amax[cls].max()),
                "p999": 2.0 ** (LOG2_MIN + (k + 1) * (LOG2_MAX - LOG2_MIN) / BINS),
                "top32_share": top / energy if energy else math.nan}


def position_classes(image_mask, include):
    nothing = torch.zeros_like(image_mask)
    if image_mask.any():
        classes = {"T": nothing, "I": image_mask, "TI": ~image_mask}
    else:
        classes = {"T": ~image_mask, "I": nothing, "TI": nothing}
    return {c: m & include for c, m in classes.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", help='"tiny" for tests')
    parser.add_argument("--out", default=str(config.path("results") / "activations"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, help="records per stratum")
    parser.add_argument("--ratio", type=float, default=2.0)
    parser.add_argument("--share", type=float, default=0.2)
    args = parser.parse_args()
    model, sequences = hf.load_model(args.model, args.device), hf.Sequences(args.model)
    if args.device != "cpu":
        hf.check_fast_kernels()
    first_unit = {}
    for unit in units_for_model(model):
        if unit["block"] in ("full_attention", "gdn", "mlp", "lm_head"):
            first_unit.setdefault(unit["input_site"], unit)
    stats, now, hooks = {}, {}, []
    for site, unit in first_unit.items():
        module = model.get_submodule(unit["members"][0])
        stats[site] = SiteStats(module.in_features, args.device)
        if unit["block"] != "lm_head":       # lm_head reads the final hidden state, taken from the forward below
            hooks.append(module.register_forward_pre_hook(
                lambda _, inputs, site=site: stats[site].update(inputs[0][0], now["masks"], now["stratum"])))
    records = read_records("calib", limit=args.limit)
    for k, (record, skip) in enumerate(zip(records, hf.repeated_prefix_tokens(records)), 1):
        batch, _, image_mask = sequences.inputs(record, args.device)
        include = torch.ones_like(image_mask)
        include[:skip] = False
        masks = {c: m.to(args.device) for c, m in position_classes(image_mask, include).items()}
        now.update(masks=masks, stratum=record["stratum"])
        hidden = hf.hidden_states(model, batch)
        stats["final_norm_out"].update(hidden, masks, record["stratum"])
        if k % 10 == 0 or k == len(records):
            print(f"   {k}/{len(records)} records", flush=True)
    for hook in hooks:
        hook.remove()

    scales, table, channels = {}, {}, {}
    for site, s in stats.items():
        table[site] = {c: v for c in CLASSES if (v := s.summary(c))}
        channels.update({f"{site}|{c}|amax": s.amax[c].cpu().contiguous() for c in table[site]})
        amax = max(v["amax"] for v in table[site].values())
        scales[site] = {"amax": amax, "global_scale": float(input_global_scale(amax)), "set_by": s.largest[1]}
        text, image = table[site].get("T") or table[site].get("TI"), table[site].get("I")
        if text and image:
            ratio = image["amax"] / text["amax"] if text["amax"] else math.inf
            share = abs(image["top32_share"] - text["top32_share"])
            scales[site].update(image_to_text_amax=ratio, top32_share_difference=share,
                                flagged=ratio > args.ratio or share > args.share)
    from safetensors.torch import save_file
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(channels, str(out / "act_channels.safetensors"))
    (out / "act_stats.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    (out / "act_scales.json").write_text(json.dumps(scales, indent=1) + "\n", encoding="utf-8")
    config.write_record(out, "activation_stats", records=len(records), sites=len(scales))
    flagged = {site: v for site, v in scales.items() if v.get("flagged")}
    print(f"{len(scales)} input sites, {len(flagged)} flagged")
    for site, v in flagged.items():
        print(f"   {site:20s} amax image/text {v['image_to_text_amax']:.2f}, "
              f"top-32 share difference {v['top32_share_difference']:.3f}")
    print("the largest |x| of each site came from:",
          dict(collections.Counter(v["set_by"] for v in scales.values()).most_common()))


if __name__ == "__main__":
    main()
