"""
Searches a smoothing strength for every smoothing point and saves the smoothed BF16 model (llmopt/fq/smooth.py explains
the method). Build NVFP4 checkpoints from it with build.py --base.

  python stages/05_nvfp4_recipes/smooth_search.py [--tokens 8192]

1. One pass over the calibration records keeps --tokens activation rows at every smoothing point, sampled uniformly
   over all positions (about 3.5 MB of host memory per token).
2. For every point, the strength with the smallest NVFP4 output error is chosen; no smoothing is a candidate.
3. The factors are folded into the weights. The function must not change beyond BF16 rounding: check that the smoothed
   BF16 model's KL is close to BF16's own (stages/03_kl_proxy/engine_gap.py --model <folder>).
Writes <checkpoints>/<name>/ with smooth.json (per point: strength and errors). Its activation scales differ from the
original model's: run stages/04_diagnosis/activation_stats.py --model <folder> --out <folder>. GPU, quantization image.
"""

import argparse
import collections
import json

import torch

from llmopt import checkpoint, config, model as hf
from llmopt.data import read_records
from llmopt.fq import smooth


def sample_plan(records, tokens, seed=0):
    """Per record, the positions to keep: `tokens` in all, in proportion to each record's length without the prefix
    that an earlier record already contributed."""
    generator = torch.Generator().manual_seed(seed)
    spans = [(skip, len(r["prompt_token_ids"]) + len(r["output_token_ids"]))
             for r, skip in zip(records, hf.repeated_prefix_tokens(records))]
    lengths = torch.tensor([end - start for start, end in spans], dtype=torch.float64)
    share = lengths / lengths.sum() * tokens
    counts = share.floor().long()
    counts[torch.argsort(share - counts, descending=True)[:tokens - int(counts.sum())]] += 1
    return [torch.sort(start + torch.randperm(end - start, generator=generator)[:min(count, end - start)]).values
            for (start, end), count in zip(spans, counts.tolist())]


def collect(model, sequences, records, plan, points, device):
    """{input site: [tokens, channels]} activations (CPU) at the planned positions, and each channel's maximum over
    every calibration position."""
    modules, now, hooks = dict(model.named_modules()), {"row": 0}, []
    total, buffers, amax = sum(len(p) for p in plan), {}, {}
    for point in points:
        site, consumer = point["site"], modules[point["consumers"][0]]
        buffers[site] = torch.empty((total, consumer.in_features), dtype=torch.bfloat16)
        amax[site] = torch.zeros(consumer.in_features, device=device)

        def hook(_, inputs, site=site):
            x, index = inputs[0][0], now["index"]
            buffers[site][now["row"]:now["row"] + len(index)] = x[index.to(x.device)].to("cpu", torch.bfloat16)
            amax[site] = torch.maximum(amax[site], x[now["skip"]:].float().abs().amax(0))
        hooks.append(consumer.register_forward_pre_hook(hook))
    for record, index, skip in zip(records, plan, hf.repeated_prefix_tokens(records)):
        now.update(index=index, skip=skip)
        hf.hidden_states(model, sequences.inputs(record, device)[0])
        now["row"] += len(index)
    for hook in hooks:
        hook.remove()
    return buffers, amax


def save(model, source, out):
    """The smoothed model plus what transformers does not load: the MTP draft layer's tensors."""
    weights, writer = model.state_dict(), checkpoint.ShardWriter(out)
    out.mkdir(parents=True)
    original = checkpoint.Tensors(source)
    for name in sorted(original):
        writer.add(name, (weights[name] if name in weights else original[name]).detach().cpu())
    writer.finish()
    (out / "config.json").write_text((source / "config.json").read_text(encoding="utf-8"), encoding="utf-8")
    checkpoint.copy_nonweight(source, out)
    missing = [n for n in original if n not in weights and not n.startswith("mtp.")]
    if missing:
        print(f"   copied unchanged, not part of the loaded model: {missing[:5]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="smoothed_bf16")
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--limit", type=int, help="calibration records per stratum")
    args = parser.parse_args()
    out, source = config.path("checkpoints") / args.name, config.model_path()
    if out.exists():
        raise SystemExit(f"{out} exists: remove it or choose another --name")
    model, sequences = hf.load_model(), hf.Sequences()
    hf.check_fast_kernels()
    records, points = read_records("calib", limit=args.limit), smooth.mappings(model)
    probes = [sequences.inputs(r, "cuda")[0] for r in (records[0], records[-1])]
    before = [hf.hidden_states(model, p).float().cpu() for p in probes]
    buffers, amax = collect(model, sequences, records, sample_plan(records, args.tokens), points, "cuda")
    modules, report, chosen = dict(model.named_modules()), [], {}
    for point in points:
        site = point["site"]
        weights = [modules[c].weight.data for c in point["consumers"]]
        alpha, factors, errors = smooth.search(buffers[site].to("cuda"), weights, amax[site])
        chosen[site] = factors.cpu()
        report.append({"site": site, "alpha": alpha, "error_vs_none": errors[alpha] / errors[None]
                       if errors[None] else None, "errors": {str(a): e for a, e in errors.items()}})
    for point in points:              # fold only after every search: the searches read the original weights
        smooth.fold(model, point, chosen[point["site"]])
    for p, reference in zip(probes, before):
        change = (hf.hidden_states(model, p).float().cpu() - reference).abs().mean() / reference.abs().mean()
        print(f"   hidden states after folding: mean relative change {float(change):.2e}")
    print("   (BF16 rounding of the folded weights: around 0.1 is normal. The KL of the smoothed model decides)")
    save(model, source, out)
    (out / "smooth.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    config.write_record(out, "smooth_search", records=len(records), tokens=args.tokens)
    print("strengths chosen:", dict(collections.Counter(str(r["alpha"]) for r in report).most_common()))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
