"""
Latency on your own prompts, one greedy request at a time.

  python stages/10_single_request/latency.py --name no_speculation
  python stages/10_single_request/latency.py --name mtp4 --strata application chat reasoning
  python stages/10_single_request/latency.py --name mtp4_prefix --prefix-ab        with and without prefix caching

The prompts are the scoring records (exact token ids), and the model stops on its own. Greedy outputs can still differ
between two starts of the same server in compiled mode, so compare time per token, not end-to-end time or texts. To
compare texts, start both servers with -O0 (eager mode) and pinned kernels (stages/13_profiling/seed_tactics.py).
--prefix-ab sends every prompt twice, once with a cache salt of its own, so that it cannot reuse a cached prefix.
--repeat 2 checks that outputs repeat within one server start.
Writes <results>/latency/prompts_<name>.jsonl; compare.py reads two of them.
"""

import argparse
import asyncio
import statistics
import uuid

from llmopt import config
from llmopt.data import read_records
from llmopt.eval.client import client, served_model, stream
from llmopt.serving.metrics import scrape, tokens_per_step


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--strata", nargs="*", default=["application"])
    parser.add_argument("--limit", type=int, help="prompts per stratum")
    parser.add_argument("--max-tokens", type=int, default=15000)
    parser.add_argument("--prefix-ab", action="store_true")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    context, out, rows = config.load_config("application.yaml")["context_tokens"], config.path("results") / "latency", []
    records = read_records("score", args.strata, args.limit)
    skipped = [r for r in records if r.get("image")]              # token ids alone cannot carry an image
    records = [r for r in records if not r.get("image")]
    if skipped:
        print(f"{len(skipped)} records with an image skipped")
    async with client(args.url, 1) as http:
        model = await served_model(http)

        async def send(record, **extra):
            ids = record["prompt_token_ids"]
            return await stream(http, {"model": model, "prompt": ids, "temperature": 0.0, "return_token_ids": True,
                                       "max_tokens": min(args.max_tokens, context - len(ids)), **extra},
                                "/v1/completions")
        for record in records[:2]:                                # warm-up: kernels, and the shared prefix
            await send(record, max_tokens=32)
        start = await scrape(http)
        for repeat in range(args.repeat):
            for number, record in enumerate(records):
                variants = [("reused", {})]
                if args.prefix_ab:
                    variants.append(("bypassed", {"cache_salt": uuid.uuid4().hex}))
                for cache, extra in variants[::-1] if number % 2 else variants:
                    before = await scrape(http)
                    result = await send(record, **extra)
                    if "error" in result:
                        raise SystemExit(f"{record['id']}: {result['error']}")
                    rows.append({"id": record["id"], "stratum": record["stratum"], "kind": record.get("kind"),
                                 "repeat": repeat, "prefix_cache": cache,
                                 "tokens_per_step": tokens_per_step(before, await scrape(http)),
                                 **{k: result[k] for k in ("prompt_tokens", "output_tokens", "finish_reason", "ttft_s",
                                                           "tpot_ms", "e2e_s", "output_token_ids")}})
        accepted = tokens_per_step(start, await scrape(http))
    config.write_jsonl(out / f"prompts_{args.name}.jsonl", rows)
    config.write_record(out, f"prompts_{args.name}", model=model)
    for cache in sorted({r["prefix_cache"] for r in rows}):
        chosen = [r for r in rows if r["prefix_cache"] == cache]
        middle = {m: statistics.median(r[m] for r in chosen if r[m] is not None)
                  for m in ("ttft_s", "tpot_ms", "e2e_s", "output_tokens")}
        print(f"{args.name}, prefix cache {cache}: {len(chosen)} requests, medians: TTFT {middle['ttft_s']:.3f} s, "
              f"TPOT {middle['tpot_ms']:.2f} ms, end to end {middle['e2e_s']:.2f} s, {middle['output_tokens']:.0f} "
              "tokens")
    print(f"tokens per decoding step: {accepted:.2f}" if accepted else "no speculative decoding")
    if args.repeat > 1:
        texts = {}
        for r in rows:
            texts.setdefault((r["id"], r["prefix_cache"]), set()).add(tuple(r["output_token_ids"]))
        print(f"identical on every repeat: {sum(len(v) == 1 for v in texts.values())} of {len(texts)}")


if __name__ == "__main__":
    asyncio.run(main())
