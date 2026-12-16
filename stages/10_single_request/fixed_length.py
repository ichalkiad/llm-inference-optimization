"""
Latency at fixed prompt and output lengths: every model does exactly the same work.

  python stages/10_single_request/fixed_length.py --name b_star
  python stages/10_single_request/fixed_length.py --name b_star --requests 50 --tail-requests 20

One request at a time. Prompts are random token ids of the lengths in configs/application.yaml, so no prefix is reused
and every prompt is prefilled whole; the output length (the median, then the 90th percentile) is forced.
Random prompts suit this comparison of models without speculation. With speculation their continuations turn repetitive
and nearly every draft is accepted: measure that with latency.py, on real prompts.
Writes <results>/latency/fixed_<name>.json (read by stages 06 and 08) and the single requests as .jsonl.
"""

import argparse
import asyncio
import random
import json
import statistics

from llmopt import config
from llmopt.eval.client import client, served_model, stream
from llmopt.stats import percentile

TOKEN_IDS = (1000, 100000)               # ordinary vocabulary, far from the special tokens


async def one(http, model, rng, prompt, output):
    ids = [rng.randrange(*TOKEN_IDS) for _ in range(prompt)]
    result = await stream(http, {"model": model, "prompt": ids, "max_tokens": output, "min_tokens": output,
                                 "ignore_eos": True, "temperature": 0.0}, "/v1/completions")
    if "error" in result:
        raise SystemExit(f"request failed: {result['error']}")
    if (result["prompt_tokens"], result["output_tokens"]) != (prompt, output):
        raise SystemExit(f"asked for {prompt} + {output} tokens, got {result['prompt_tokens']} + "
                         f"{result['output_tokens']}")
    return result


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=50, help="per request kind, at the median output length")
    parser.add_argument("--tail-requests", type=int, default=20, help="the same at the 90th percentile")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out, rng = config.path("results") / "latency", random.Random(args.seed)
    cases, rows = {}, []
    async with client(args.url, 1) as http:
        model = await served_model(http)
        for _ in range(2):                                     # warm-up, not timed
            await one(http, model, rng, 512, 16)
        for quantile, count in (("p50", args.requests), ("p90", args.tail_requests)):
            for kind, spec in config.load_config("application.yaml")["requests"].items():
                prompt, output = spec["prompt_tokens"], spec["output_tokens"][quantile]
                results = [await one(http, model, rng, prompt, output) for _ in range(count)]
                if not results:
                    continue
                rows += [{"case": f"{kind}:{output}", **{k: r[k] for k in ("prompt_tokens", "output_tokens", "ttft_s",
                                                                          "tpot_ms", "e2e_s")}} for r in results]
                case = {m: statistics.median(r[m] for r in results) for m in ("ttft_s", "tpot_ms", "e2e_s")}
                cases[f"{kind}:{output}"] = {**case, "prompt_tokens": prompt, "output_tokens": output,
                                             "e2e_p95_s": percentile([r["e2e_s"] for r in results], 95),
                                             "requests": count}
                print(f"{kind}: {prompt} + {output} tokens, {count} requests: TTFT {case['ttft_s']:.3f} s, TPOT "
                      f"{case['tpot_ms']:.2f} ms, end to end {case['e2e_s']:.2f} s", flush=True)
    config.write_jsonl(out / f"fixed_{args.name}.jsonl", rows)
    (out / f"fixed_{args.name}.json").write_text(json.dumps({"model": model, "cases": cases}, indent=2) + "\n",
                                                 encoding="utf-8")
    config.write_record(out, f"fixed_{args.name}", model=model)


if __name__ == "__main__":
    asyncio.run(main())
