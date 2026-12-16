"""
Load-tests a running server with the requests of make_requests.py.

  python stages/12_load/load_test.py --name my_model --concurrency 1 8 16 32 40
  python stages/12_load/load_test.py --name my_model --rates 0.2 0.4 0.6 0.8        requests per second, at random

--concurrency keeps c requests in flight (closed loop): a request starts when another one ends. --rates sends requests
at random times (Poisson arrivals) whether or not the server keeps up. The same random draws, scaled, serve every rate.
Sampling comes from configs/serving.yaml and the output is not capped. Every point uses its own cache salt, so prompts
are never reused between points, while the shared instructions, sent once beforehand, are reused within one.

--profile-after S starts a profiler capture S seconds into each point, once the load is steady (a server started with
--nsys; stages/13_profiling).
Writes <results>/load/<name>/<point>/{requests,metrics}.jsonl. analyse.py turns them into a table.
"""

import argparse
import asyncio
import json
import math
import random
import time

from llmopt import config
from llmopt.data import inline_images, shared_instructions
from llmopt.eval.client import client, run_all, served_model, stream
from llmopt.serving.metrics import record


async def at_random_times(http, payloads, rate, on_result):
    """Poisson arrivals: exponential gaps between the starts."""
    rng, start, at, tasks = random.Random(42), time.perf_counter(), 0.0, []

    async def one(index):
        on_result(index, await stream(http, payloads[index]()))
    for index in range(len(payloads)):
        await asyncio.sleep(max(0.0, start + at - time.perf_counter()))
        tasks.append(asyncio.create_task(one(index)))
        at += rng.expovariate(1.0) / rate
    await asyncio.gather(*tasks)


async def capture(http, after):
    """Starts a profiler capture after a delay; the server stops it by itself (--nsys-steps)."""
    await asyncio.sleep(after)
    response = await http.post("/start_profile")
    print(f"   /start_profile: HTTP {response.status_code}", flush=True)


async def run_point(http, model, rows, point, args, sampling, instructions, data):
    out = config.path("results") / "load" / args.name / point["name"]
    if (out / "requests.jsonl").exists():
        raise SystemExit(f"{out} exists: choose another --name")
    out.mkdir(parents=True, exist_ok=True)
    common = {"model": model, **sampling, "cache_salt": f"{args.name}-{point['name']}-{time.time():.0f}"}
    if instructions:
        await stream(http, {**common, "messages": [{"role": "user", "content": instructions}],
                            "max_completion_tokens": 1})

    def payload(row):
        extra = {"tools": row["tools"], "tool_choice": "none"} if row.get("tools") else {}
        return {**common, "messages": inline_images(row["messages"], data), **extra}
    payloads = [lambda row=row: payload(row) for row in rows[:point["requests"]]]
    failed = 0
    with open(out / "requests.jsonl", "w", encoding="utf-8") as handle:
        def store(index, result):
            nonlocal failed
            failed += "error" in result
            handle.write(json.dumps({"index": index, "kind": rows[index]["kind"],
                                     **{k: v for k, v in result.items() if k not in ("text", "reasoning")}}) + "\n")
            handle.flush()
        background = [asyncio.create_task(record(http, out / "metrics.jsonl"))]
        if args.profile_after:
            background.append(asyncio.create_task(capture(http, args.profile_after)))
        start = time.time()
        if "rate" in point:
            await at_random_times(http, payloads, point["rate"], store)
        else:
            await run_all(http, payloads, point["concurrency"], store)
        for task in background:
            task.cancel()
    (out / "point.json").write_text(json.dumps({**point, "seconds": time.time() - start}, indent=2) + "\n")
    print(f"{point['name']}: {len(payloads)} requests in {time.time() - start:.0f} s, {failed} failed", flush=True)


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="one name per server start")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, nargs="*", default=[])
    parser.add_argument("--rates", type=float, nargs="*", default=[])
    parser.add_argument("--requests", type=int, help="per point (default: 10 per request in flight, 100 to 400; for "
                        "rates, 15 minutes of arrivals, 40 to 400)")
    parser.add_argument("--profile-after", type=float, default=0.0)
    args = parser.parse_args()
    points = [{"name": f"c{c:03d}", "concurrency": c, "requests": args.requests or min(400, max(100, 10 * c))}
              for c in args.concurrency]
    points += [{"name": f"r{r:.3f}", "rate": r, "requests": args.requests or min(400, max(40, math.ceil(900 * r)))}
               for r in args.rates]
    if not points:
        parser.error("give --concurrency or --rates")
    data = config.path("data")
    rows = config.read_jsonl(data / "load_requests.jsonl")
    instructions = shared_instructions([r["messages"] for r in config.read_jsonl(data / "candidates" /
                                                                                 "application.jsonl")])
    sampling = config.load_config("serving.yaml")["sampling"]
    async with client(args.url, max([len(rows) if args.rates else 1, *args.concurrency])) as http:
        model = await served_model(http)
        config.write_record(config.path("results") / "load" / args.name, "load_test", model=model, sampling=sampling)
        for point in points:
            point["requests"] = min(point["requests"], len(rows))
            await run_point(http, model, rows, point, args, sampling, instructions, data)


if __name__ == "__main__":
    asyncio.run(main())
