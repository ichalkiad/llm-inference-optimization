"""
The BF16 reference: the model's top-128 log-probabilities at every scored position, and the noise floor.

  python stages/03_kl_proxy/reference.py cache      one forward per scoring record -> <references>/<id>.safetensors
  python stages/03_kl_proxy/reference.py noise      the same records, batched and left-padded, against that reference

Scored positions are those whose next token lies in the response, thinking included. Full-sequence logits are never
materialized. "noise" is BF16 against itself: padding and batching change the floating-point results slightly, and no
quantization effect smaller than that can be resolved. All later KL values are reported in multiples of it.

GPU, in the quantization image (docker/). "cache" resumes where it stopped.
"""

import argparse
import collections
import json
import time
from pathlib import Path

import torch

from llmopt import config, model as hf
from llmopt.data import read_records
from llmopt.fq import metrics
from llmopt.scoring import load_reference, score_positions


def cache(args):
    from safetensors.torch import save_file
    out = Path(args.references)
    out.mkdir(parents=True, exist_ok=True)
    model, sequences = hf.load_model(args.model, args.device), hf.Sequences(args.model)
    if args.device != "cpu":
        print("Gated DeltaNet kernels:", hf.check_fast_kernels(), flush=True)
    records = [r for r in read_records("score", args.strata, args.limit)
               if not (out / f"{r['id']}.safetensors").exists()]
    started, total = time.time(), 0
    for k, record in enumerate(records, 1):
        batch, _, _ = sequences.inputs(record, args.device)
        positions = sequences.scored_positions(record)
        ids, logp = hf.topk_logprobs(model, hf.hidden_states(model, batch), positions, k=metrics.TOPK)
        partial = out / f"{record['id']}.partial"
        save_file({"topk_ids": ids.contiguous(), "topk_logp": logp.contiguous(),
                   "positions": positions.to(torch.int32).contiguous()}, str(partial))
        partial.rename(out / f"{record['id']}.safetensors")
        total += len(positions)
        if k % 10 == 0 or k == len(records):
            print(f"   {k}/{len(records)} records, {total:,} positions, {time.time() - started:.0f} s", flush=True)
    config.write_record(out, "reference", records=len(records), positions=total, topk=metrics.TOPK)


def batches(records, size, max_tokens):
    """Groups of at most `size` records and max_tokens padded tokens; records are sorted by length."""
    groups, current = [], []
    for record in records:
        tokens = len(record["prompt_token_ids"]) + len(record["output_token_ids"])
        if current and (len(current) == size or (len(current) + 1) * tokens > max_tokens):
            groups.append(current)
            current = []
        current.append(record)
    return groups + [current] if current else groups


def left_padded(sequences, group, pad, device):
    """One padded batch for a group of records, and each record's offset."""
    items = [sequences.inputs(r, "cpu")[0] for r in group]
    length = max(b["input_ids"].shape[1] for b in items)
    ids = torch.full((len(group), length), pad, dtype=torch.long)
    mask, types, offsets = torch.zeros_like(ids), torch.zeros_like(ids), []
    for row, item in enumerate(items):
        n = item["input_ids"].shape[1]
        ids[row, length - n:] = item["input_ids"][0]
        types[row, length - n:] = item["mm_token_type_ids"][0]
        mask[row, length - n:] = 1
        offsets.append(length - n)
    batch = {"input_ids": ids, "attention_mask": mask, "mm_token_type_ids": types}
    images = [b for b in items if "pixel_values" in b]
    if images:
        batch["pixel_values"] = torch.cat([b["pixel_values"] for b in images])
        batch["image_grid_thw"] = torch.cat([b["image_grid_thw"] for b in images])
    return {k: v.to(device) for k, v in batch.items()}, offsets


def noise(args):
    model, sequences = hf.load_model(args.model, args.device), hf.Sequences(args.model)
    pad = model.config.text_config.eos_token_id
    pad = pad[0] if isinstance(pad, (list, tuple)) else (pad or 0)
    records = [r for r in read_records("score", args.strata, args.limit)
               if (Path(args.references) / f"{r['id']}.safetensors").exists()]
    records.sort(key=lambda r: len(r["prompt_token_ids"]) + len(r["output_token_ids"]))
    kl_by, flip_by, done = collections.defaultdict(list), collections.defaultdict(list), 0
    for group in batches(records, args.batch, args.max_batch_tokens):
        batch, offsets = left_padded(sequences, group, pad, args.device)
        with torch.no_grad():
            hidden = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state
        for row, record in enumerate(group):
            reference = load_reference(args.references, record["id"])
            kl, flip = score_positions(model, hidden[row], reference["positions"].long() + offsets[row], reference)
            kl_by[record["stratum"]].append(kl)
            flip_by[record["stratum"]].append(flip)
        done += len(group)
        print(f"   {done}/{len(records)} records", flush=True)
    summary, out = metrics.summarize(kl_by, flip_by), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "noise_floor.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    config.write_record(out, "noise_floor", batch=args.batch, max_batch_tokens=args.max_batch_tokens)
    print(f"{'stratum':18s} {'positions':>10s} {'mean KL':>10s} {'p99':>10s} {'flips':>8s}")
    for stratum, s in sorted(summary.items()):
        print(f"{stratum:18s} {s['positions']:10,} {s['mean']:10.2e} {s['p99']:10.2e} {s['flip_rate']:8.3%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["cache", "noise"])
    parser.add_argument("--model", help='a folder or Hugging Face id (default: configs/model.yaml); "tiny" for tests')
    parser.add_argument("--references", default=str(config.path("references")))
    parser.add_argument("--out", default=str(config.path("results") / "kl"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--strata", nargs="*")
    parser.add_argument("--limit", type=int, help="records per stratum")
    parser.add_argument("--batch", type=int, default=4, help="noise: records per batch")
    parser.add_argument("--max-batch-tokens", type=int, default=65536, help="noise: padded tokens per batch")
    args = parser.parse_args()
    {"cache": cache, "noise": noise}[args.step](args)


if __name__ == "__main__":
    main()
