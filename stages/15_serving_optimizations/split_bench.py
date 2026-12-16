"""
Times FlashInfer's decode attention kernel against the number of pieces each request's KV sequence is cut into.

  python stages/15_serving_optimizations/split_bench.py
  python stages/15_serving_optimizations/split_bench.py --prefix-tokens 8000       your shared instructions, in tokens

FlashInfer's rule gives few pieces at high concurrency, so part of the GPU idles (llmopt/serving/site/llmopt_xqa_split.py
explains it). This finds the count to put into LLMOPT_XQA_SPLIT for your model, sequence lengths and GPU.

The call is the one a decoding step makes: the model's head counts, KV pages allocated as vLLM does, the shared prompt
prefix in the same pages for every request, and drafts + 1 query tokens under the draft mask. Sequence lengths come from
the request mix in configs/application.yaml plus a random part of the output. Four KV caches take turns, so that the
keys come from memory and not from the L2 cache. The output is also compared with an FP32 computation.
GPU, in the serving image; no server may be running. Writes <results>/attention_splits.csv.
"""

import argparse
import csv
import json
import math
import random
import statistics

import torch

from llmopt import config
from llmopt.serving.site.llmopt_xqa_split import original_splits

PAGE = 16                      # tokens per page of the kernel
LAYERS = 4                     # KV caches that take turns
WORKSPACE = 394 * 2**20        # vLLM's FlashInfer workspace: 8 MiB of semaphores, then scratch
SEMAPHORES = 8 * 2**20
CALLS, WARMUP = 30, 5


def page_table(lengths, prefix_pages, width, device):
    """Page numbers per request: the shared prefix first, then pages of its own."""
    table, following = torch.zeros(len(lengths), width, dtype=torch.int32), prefix_pages
    for row, length in enumerate(lengths):
        pages = math.ceil(length / PAGE)
        table[row, :prefix_pages] = torch.arange(prefix_pages)
        table[row, prefix_pages:pages] = torch.arange(following, following + pages - prefix_pages)
        following += pages - prefix_pages
    return table.to(device)


class Attention:
    def __init__(self, text, device):
        self.heads, self.kv_heads = text["num_attention_heads"], text["num_key_value_heads"]
        self.dim, self.device = text["head_dim"], device
        self.workspace = torch.zeros(WORKSPACE, dtype=torch.uint8, device=device)

    def __call__(self, q, cache, table, lengths, tokens, mask, splits, out):
        from flashinfer.xqa import xqa
        keys, values = cache.unbind(1)
        batch = len(lengths)
        shape = (batch, tokens, self.heads, self.dim) if tokens > 1 else (batch, self.heads, self.dim)
        xqa(q.view(shape).unsqueeze(1), keys, values, table, lengths.unsqueeze(1), out.view(shape).unsqueeze(1),
            self.workspace[SEMAPHORES:], self.workspace[:SEMAPHORES], self.kv_heads, PAGE, q_scale=1.0, kv_scale=1.0,
            kv_layout="NHD", sm_count=splits * batch * self.kv_heads, enable_pdl=True, rcp_out_scale=1.0,
            q_seq_len=tokens, mask=mask)

    def reference(self, q, cache, table, lengths, tokens):
        """The same attention in FP32. Query i of a request sees the keys before its own position, and its own."""
        out, groups = [], self.heads // self.kv_heads
        for row, length in enumerate(lengths.tolist()):
            pages = table[row, :math.ceil(length / PAGE)].long()
            keys, values = (cache[pages, i].reshape(-1, self.kv_heads, self.dim)[:length].float() for i in (0, 1))
            queries = q.view(len(lengths), tokens, self.kv_heads, groups, self.dim)[row].float()
            scores = torch.einsum("qhgd,khd->hgqk", queries, keys) / math.sqrt(self.dim)
            limit = length - tokens + torch.arange(tokens, device=q.device)
            scores = scores.masked_fill(torch.arange(length, device=q.device) > limit[:, None], float("-inf"))
            out.append(torch.einsum("hgqk,khd->qhgd", scores.softmax(-1), values).reshape(tokens, self.heads, self.dim))
        return torch.cat(out)


def median_us(call):
    for i in range(WARMUP):
        call(i % LAYERS)
    events = [[torch.cuda.Event(enable_timing=True) for _ in range(2)] for _ in range(CALLS)]
    for i, (start, end) in enumerate(events):
        start.record()
        call(i % LAYERS)
        end.record()
    torch.cuda.synchronize()
    return statistics.median(1000 * start.elapsed_time(end) for start, end in events)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batches", type=int, nargs="*", default=[1, 2, 4, 8, 16, 24, 32, 40])
    parser.add_argument("--splits", type=int, nargs="*", default=[1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 20, 24, 32, 47])
    parser.add_argument("--drafts", type=int, default=4)
    parser.add_argument("--prefix-tokens", type=int, default=0, help="length of the prompt prefix all requests share "
                        "(about 8000 in the tutorial); it decides how much more pieces help under load")
    parser.add_argument("--draws", type=int, default=3, help="random sets of sequence lengths")
    args = parser.parse_args()
    from vllm.v1.attention.backends.flashinfer import _make_xqa_draft_block_mask
    application = config.load_config("application.yaml")
    text = json.loads((config.model_path(weights=False) / "config.json").read_text(encoding="utf-8"))["text_config"]
    device, rng = torch.device("cuda"), random.Random(0)
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    kinds, prefix = list(application["requests"].values()), args.prefix_tokens // PAGE
    longest = max(k["prompt_tokens"] + k["output_tokens"]["p90"] for k in kinds)
    width, pages = math.ceil(application["context_tokens"] / PAGE), prefix + max(args.batches) * math.ceil(longest / PAGE)
    torch.manual_seed(0)
    attention = Attention(text, device)
    caches = [0.5 * torch.randn(pages, 2, PAGE, attention.kv_heads, attention.dim, device=device, dtype=torch.bfloat16)
              for _ in range(LAYERS)]
    rows = []
    print(f"{sms} SMs; microseconds per call, * = FlashInfer's own count")
    for batch in args.batches:
        default = original_splits(sms, batch, attention.kv_heads)
        counts = sorted({s for s in args.splits if s * batch * attention.kv_heads <= 16 * sms} | {default})
        for tokens in sorted({1, args.drafts + 1}):
            mask = (_make_xqa_draft_block_mask(tokens, True, device).unsqueeze(0).expand(batch, -1, -1).contiguous()
                    if tokens > 1 else None)
            q = torch.randn(batch * tokens, attention.heads, attention.dim, device=device, dtype=torch.bfloat16)
            out, times, errors = torch.empty_like(q), {s: [] for s in counts}, {}
            for draw in range(args.draws):
                chosen = rng.choices(kinds, [k["share"] for k in kinds], k=batch)
                lengths = [k["prompt_tokens"] + rng.randint(tokens, k["output_tokens"]["p90"]) for k in chosen]
                table = page_table(lengths, prefix, width, device)
                lengths = torch.tensor(lengths, dtype=torch.int32, device=device)
                exact = attention.reference(q, caches[0], table, lengths, tokens) if draw == 0 else None
                for splits in counts:
                    times[splits].append(median_us(lambda i, s=splits: attention(q, caches[i], table, lengths, tokens,
                                                                                 mask, s, out)))
                    if draw == 0:
                        attention(q, caches[0], table, lengths, tokens, mask, splits, out)
                        errors[splits] = (out.float() - exact).abs().mean().item()
            means = {s: statistics.fmean(v) for s, v in times.items()}
            rows += [{"batch": batch, "query_tokens": tokens, "splits": s, "flashinfer_default": s == default,
                      "thread_blocks": s * batch * attention.kv_heads, "us": round(means[s], 2),
                      "mean_error_vs_fp32": errors[s]} for s in counts]
            best = min(means, key=means.get)
            print(f"batch {batch:3d}, {tokens} tokens: best {best} ({means[best]:.0f}; {means[best] / means[default]:.2f}x "
                  "the default)   " + ", ".join(f"{s}{'*' if s == default else ''}: {means[s]:.0f}" for s in counts),
                  flush=True)
    file = config.path("results") / "attention_splits.csv"
    file.parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_split = {}
    for row in rows:
        fastest = min(r["us"] for r in rows if (r["batch"], r["query_tokens"]) == (row["batch"], row["query_tokens"]))
        by_split.setdefault(row["splits"], []).append(row["us"] / fastest)
    complete = {s: max(v) for s, v in by_split.items() if len(v) == max(map(len, by_split.values()))}
    best = min(complete, key=complete.get)
    print(f"best single count: {best}, at most {100 * (complete[best] - 1):.1f}% slower than the fastest anywhere -> "
          f'LLMOPT_XQA_SPLIT: "fixed:{best}" in configs/serving.yaml\n{file}')


if __name__ == "__main__":
    main()
