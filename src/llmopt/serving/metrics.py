"""
What the server reports about itself: its Prometheus counters (/metrics) and the KV-cache layout in its log.
"""

import asyncio
import json
import re
import time
from pathlib import Path


async def scrape(http):
    """vLLM's counters and gauges, summed over labels. Histogram buckets are left out."""
    response = await http.get("/metrics")
    response.raise_for_status()
    out = {}
    for line in response.text.splitlines():
        name, _, value = line.rpartition(" ")
        name = name.split("{")[0]
        if not name.startswith("vllm:") or name.endswith(("_bucket", "_created")):
            continue
        out[name[len("vllm:"):]] = out.get(name[len("vllm:"):], 0.0) + float(value)
    return out


async def record(http, file, every=2.0):
    """Appends a sample every `every` seconds until cancelled."""
    with open(file, "w", encoding="utf-8") as handle:
        while True:
            try:
                handle.write(json.dumps({"t": time.time(), **await scrape(http)}) + "\n")
                handle.flush()
            except Exception as error:             # a missed sample must not end a load test
                print(f"   /metrics: {error!r}", flush=True)
            await asyncio.sleep(every)


def difference(before, after, name):
    return after[name] - before[name] if name in before and name in after else None


def tokens_per_step(before, after):
    """Mean acceptance length of speculative decoding: 1 + accepted drafts per step; None without speculation."""
    drafts = difference(before, after, "spec_decode_num_drafts_total")
    accepted = difference(before, after, "spec_decode_num_accepted_tokens_total")
    return 1 + accepted / drafts if drafts else None


def cache_layout(log):
    """What the server's log says about its KV cache: {"block_tokens", "memory_gib", "tokens"}."""
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    block = re.search(r"attention block size to (\d+) tokens", text)
    memory = re.search(r"Available KV cache memory: ([0-9.]+) GiB", text)
    tokens = re.search(r"GPU KV cache size: ([0-9,]+) tokens", text)
    if not memory or not tokens:
        raise SystemExit(f"{log}: no KV-cache lines; did the server start?")
    return {"block_tokens": int(block[1]) if block else None, "memory_gib": float(memory[1]),
            "tokens": int(tokens[1].replace(",", ""))}


def requests_that_fit(layout, text_config, lengths, drafts, kv_bytes=2):
    """
    {request tokens: how many such requests fit at once} on a hybrid model (attention + recurrent layers).

    vLLM 0.29 keeps one pool of equal blocks. A block holds `block_tokens` tokens of K and V for a group of attention
    layers, or one recurrent state for a group of as many recurrent layers. A request needs its tokens in blocks, plus
    2 + drafts copies of every recurrent state: the running one, one at the last block boundary, one per draft token.
    Checked for this model and this vLLM version only: compare with the "Maximum concurrency" line of the server log.
    """
    kinds = list(text_config["layer_types"])
    recurrent = sum("attention" not in kind or "linear" in kind for kind in kinds)
    attention = len(kinds) - recurrent + (1 if drafts else 0)           # the draft layer has its own K and V
    page = layout["block_tokens"] * text_config["num_key_value_heads"] * text_config["head_dim"] * 2 * kv_bytes
    blocks = int(layout["memory_gib"] * 2**30 // (attention * page))
    states = -(-recurrent // attention) * (2 + drafts)
    return {n: blocks // (-(-n // layout["block_tokens"]) + states) for n in lengths}
