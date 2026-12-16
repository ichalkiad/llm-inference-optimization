"""
A checkpoint's KL to the BF16 reference through vLLM, the engine that will serve it.

  python stages/03_kl_proxy/engine_gap.py --name bf16                            the engine gap: BF16 through vLLM
  python stages/03_kl_proxy/engine_gap.py --name b_star --model <checkpoint>     a real quantized checkpoint
  python stages/03_kl_proxy/engine_gap.py --dry-run                              check the prompts, no GPU

vLLM and Hugging Face run different kernels, so even BF16 through vLLM has a small KL to the Hugging Face reference: the
engine gap. A checkpoint's KL through vLLM includes it, so compare with the "bf16" run.

Each record goes in as token ids with its image: every run of image placeholders is collapsed to one, vLLM expands it
again, and the expanded prompt must equal the stored ids. prompt_logprobs[t + 1] is the distribution of token t + 1
given the tokens before it. vLLM computes these per prefill chunk over the whole vocabulary, outside its memory budget
(about 14 GB at 8,192 tokens), which is why --gpu-memory-utilization is lower than in serving.
GPU, in the serving image; no server may be running.
"""

import argparse
import collections
import itertools
import json
from pathlib import Path

import torch

from llmopt import config
from llmopt.data import read_records
from llmopt.fq import metrics
from llmopt.scoring import load_reference, weighted_mean


def collapse_images(ids, image_token):
    """Each run of image placeholders becomes one."""
    out = []
    for is_image, run in itertools.groupby(ids, key=lambda t: t == image_token):
        out += [image_token] if is_image else list(run)
    return out


def prompt_of(record, image_token, data):
    from PIL import Image
    ids = record["prompt_token_ids"] + record["output_token_ids"]
    prompt = {"prompt_token_ids": collapse_images(ids, image_token)}
    if image_token in ids:
        prompt["multi_modal_data"] = {"image": Image.open(data / record["image"]["path"]).convert("RGB")}
    return ids, prompt


def top_logprobs(prompt_logprobs, positions):
    """The engine's own top-128 at the scored positions: (ids, log-probabilities)."""
    ids = torch.full((len(positions), metrics.TOPK), -1, dtype=torch.long)
    values = torch.full((len(positions), metrics.TOPK), float("-inf"))
    for row, t in enumerate(positions.tolist()):
        entry = prompt_logprobs[t + 1] or {}
        ranked = sorted((v.rank, token, v.logprob) for token, v in entry.items() if v.rank <= metrics.TOPK)
        for column, (_, token, logprob) in enumerate(ranked):
            ids[row, column], values[row, column] = token, logprob
    return ids, values


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="bf16", help="output name")
    parser.add_argument("--model", help="checkpoint folder (default: the BF16 model)")
    parser.add_argument("--references", default=str(config.path("references")))
    parser.add_argument("--out", default=str(config.path("results") / "kl_engine"))
    parser.add_argument("--strata", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--max-model-len", type=int, default=34816)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.80)
    parser.add_argument("--engine-args", type=json.loads, default={}, help='more vLLM arguments as JSON, e.g. '
                        '\'{"attention_backend": "FLASHINFER", "mamba_ssm_cache_dtype": "bfloat16"}\'')
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    from transformers import AutoConfig
    bf16, data = config.model_path(), config.path("data")
    image_token = AutoConfig.from_pretrained(str(bf16)).image_token_id
    records = read_records("score", args.strata, args.limit)
    if args.dry_run:
        for record in records:
            ids, prompt = prompt_of(record, image_token, data)
            print(f"   {record['id']:40s} {len(ids):6d} tokens, {len(prompt['prompt_token_ids']):6d} given to vLLM")
        return
    from safetensors.torch import save_file
    from vllm import LLM, SamplingParams
    chunk = config.load_config("application.yaml")["prefill_chunk_tokens"]
    settings = {"dtype": "bfloat16", "max_model_len": args.max_model_len, "max_logprobs": metrics.TOPK,
                "gpu_memory_utilization": args.gpu_memory_utilization, "max_num_batched_tokens": chunk,
                "enable_prefix_caching": False, "limit_mm_per_prompt": {"image": 1}, "max_num_seqs": args.batch,
                **args.engine_args}
    llm = LLM(model=str(args.model or bf16), **settings)
    params = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=metrics.TOPK)
    kl_by, flip_by = collections.defaultdict(list), collections.defaultdict(list)
    per_position, problems = {}, []
    for start in range(0, len(records), args.batch):
        group = records[start:start + args.batch]
        prompts = [prompt_of(r, image_token, data) for r in group]
        outputs = llm.generate([p for _, p in prompts], params, use_tqdm=False)
        for record, (ids, _), output in zip(group, prompts, outputs):
            if list(output.prompt_token_ids) != ids:
                problems.append(f"{record['id']}: vLLM's expanded prompt differs from the stored ids")
                continue
            reference = load_reference(args.references, record["id"])
            kl, flip = metrics.kl_topk_sparse(reference["topk_ids"].long(), reference["topk_logp"],
                                              *top_logprobs(output.prompt_logprobs, reference["positions"].long()))
            kl_by[record["stratum"]].append(kl)
            flip_by[record["stratum"]].append(flip)
            per_position[f"{record['id']}.kl"] = kl.float().contiguous()
            per_position[f"{record['id']}.flip"] = flip.to(torch.uint8).contiguous()
        print(f"   {min(start + args.batch, len(records))}/{len(records)}", flush=True)
    strata, out = metrics.summarize(kl_by, flip_by), Path(args.out)
    result = {"model": str(args.model or bf16), "weighted_mean_kl": weighted_mean(strata, config.stratum_weights()),
              "strata": strata, "problems": problems}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    save_file(per_position, str(out / f"{args.name}_positions.safetensors"))
    config.write_record(out, args.name, engine=settings)
    print(f"{args.name}: weighted mean KL {result['weighted_mean_kl']:.3e}; {len(problems)} records not scored")
    for problem in problems[:5]:
        print("  ", problem)


if __name__ == "__main__":
    main()
