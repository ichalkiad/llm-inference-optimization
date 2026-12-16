"""
Runs public benchmarks against a server and scores every item.

  python stages/01_evaluation/run_benchmarks.py --name bf16_run1
  python stages/01_evaluation/run_benchmarks.py --name my_model_run1 --tasks mmmu mmstar --concurrency 30

Run every model with the same settings: same concurrency, same --max-tokens, same server flags apart from the model. Run
each model two or more times (run1, run2, ...): identical runs differ on some items even at temperature 0, because
batching changes rounding, and stages/01_evaluation/gate.py averages over runs.
Writes <results>/eval/<name>/<task>.jsonl, one row per item, and resumes where it stopped. Failed requests are not
stored: a rerun sends them again.
"""

import argparse
import asyncio
import json

from llmopt import config
from llmopt.eval import benchmarks
from llmopt.eval.client import client, run_all, served_model


async def run_task(http, model, task, args, out):
    file, done = out / f"{task}.jsonl", set()
    if file.exists():
        done = {r["id"] for r in config.read_jsonl(file)}
    items = [item for item in benchmarks.load(task, args.limit) if item["id"] not in done]
    if not items:
        print(f"{task}: complete ({len(done)} items)")
        return
    sampling = config.load_config("serving.yaml")["sampling"] if args.sampled else {"temperature": 0.0}
    budget = {"max_completion_tokens": args.max_tokens} if args.max_tokens else {}
    payloads = [{"model": model, "messages": [{"role": "user", "content": item["content"]}], "seed": args.seed,
                 **sampling, **budget} for item in items]
    counts = {"done": 0, "right": 0, "failed": 0}
    with open(file, "a", encoding="utf-8") as handle:
        def store(index, result):
            counts["done"] += 1
            if "error" in result:
                counts["failed"] += 1
                print(f"   {items[index]['id']}: {result['error']}", flush=True)
                return
            right = benchmarks.score(items[index], result["text"])
            counts["right"] += right
            handle.write(json.dumps({"id": items[index]["id"], "correct": right, "response": result["text"],
                                     **{k: result[k] for k in ("finish_reason", "prompt_tokens", "output_tokens",
                                                               "e2e_s")}}, ensure_ascii=False) + "\n")
            handle.flush()
            if counts["done"] % 100 == 0:
                print(f"   {task}: {counts['done']}/{len(items)}", flush=True)
        await run_all(http, payloads, args.concurrency, store)
    rows = config.read_jsonl(file)
    cut = sum(r["finish_reason"] == "length" for r in rows)
    print(f"{task}: {100 * sum(r['correct'] for r in rows) / max(1, len(rows)):.2f}% of {len(rows)} items; {cut} cut "
          f"at the token limit; {counts['failed']} failed", flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="one name per model and run")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--tasks", nargs="*", default=["mmmu", "mmstar", "ocrbench", "realworldqa"],
                        choices=sorted(benchmarks.DATASETS))
    parser.add_argument("--concurrency", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=15000, help="output budget, thinking included; 0: the rest of "
                        "the context")
    parser.add_argument("--sampled", action="store_true", help="the sampling of configs/serving.yaml instead of greedy; "
                        "give every run its own --seed")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="N items per task, spread evenly (smoke test)")
    args = parser.parse_args()
    out = config.path("results") / "eval" / args.name
    out.mkdir(parents=True, exist_ok=True)
    async with client(args.url, args.concurrency) as http:
        model = await served_model(http)
        config.write_record(out, "run", model=model, settings=vars(args))
        for task in args.tasks:
            await run_task(http, model, task, args, out)


if __name__ == "__main__":
    asyncio.run(main())
