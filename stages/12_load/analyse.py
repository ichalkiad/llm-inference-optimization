"""
Throughput and latency per load point, in the steady state.

  python stages/12_load/analyse.py my_model
  python stages/12_load/analyse.py baseline candidate --out comparison

A closed-loop point starts all its requests at once, so their prompts queue, and ends with a drain. Both distort the
numbers: measured over the whole point, the 95th percentile of the time to first token came out 4-6 times too high. The
steady window runs from the moment the first c requests have their first token until the last request starts. Output
tokens per second come from the server's own counter over that window; latencies from the requests that start in it.
Server starts differ by about 5%: compare settings within one session, and repeat the baseline in it.
Writes <results>/load/<out>.csv.
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from llmopt import config
from llmopt.serving.metrics import difference, tokens_per_step
from llmopt.stats import percentile

SHOWN = (("output_tokens_per_s", "output tok/s", ".0f"), ("requests_per_s", "requests/s", ".3f"),
         ("tpot_p50_ms", "TPOT p50 (ms)", ".1f"), ("ttft_p50_s", "TTFT p50 (s)", ".2f"), ("ttft_p95_s", "p95", ".2f"),
         ("e2e_p50_s", "e2e p50 (s)", ".1f"), ("kv_cache_peak", "KV peak", ".2f"), ("preemptions", "preempted", ".0f"),
         ("tokens_per_step", "tokens/step", ".2f"))


def steady_window(rows, in_flight):
    """(start, end): all of the first `in_flight` requests have their first token; the last request starts."""
    by_start = sorted(rows, key=lambda r: r["started"])
    return max(r["started"] + r["ttft_s"] for r in by_start[:in_flight]), by_start[-1]["started"]


def summarize(rows, samples, in_flight):
    """One point's numbers. rows: requests.jsonl; samples: metrics.jsonl; in_flight: 1 for random arrivals."""
    done = [r for r in rows if "error" not in r]
    out = {"requests": len(rows), "failed": len(rows) - len(done)}
    if not done:
        return out
    start, end = steady_window(done, in_flight)
    inside = [r for r in done if start <= r["started"] <= end]
    window = [s for s in samples if start <= s["t"] <= end]
    out.update(window_s=max(0.0, end - start), requests_in_window=len(inside))
    if samples:
        out.update(kv_cache_peak=max(s.get("kv_cache_usage_perc", 0.0) for s in samples),
                   running_peak=max(s.get("num_requests_running", 0.0) for s in samples),
                   waiting_peak=max(s.get("num_requests_waiting", 0.0) for s in samples),
                   preemptions=difference(samples[0], samples[-1], "num_preemptions_total"),
                   tokens_per_step=tokens_per_step(samples[0], samples[-1]))
    if end - start < 30 or len(window) < 2:
        return {**out, "note": "no steady window: send more requests"}
    tokens = difference(window[0], window[-1], "generation_tokens_total")
    out.update(output_tokens_per_s=tokens / (window[-1]["t"] - window[0]["t"]),
               requests_per_s=len(inside) / (end - start),
               running_mean=statistics.fmean(s.get("num_requests_running", 0.0) for s in window))
    for metric, unit in (("ttft", "s"), ("tpot", "ms"), ("e2e", "s")):
        values = [r[f"{metric}_{unit}"] for r in inside if r[f"{metric}_{unit}"] is not None]
        out.update({f"{metric}_p{q}_{unit}": percentile(values, q) for q in (50, 95)})
    starts = sorted(r["started"] for r in rows)
    gaps = [b - a for a, b in zip(starts, starts[1:])]
    if in_flight == 1 and len(gaps) > 1:           # for random arrivals: was the load what was asked for?
        out.update(arrival_rate=len(gaps) / (starts[-1] - starts[0]),
                   arrival_gap_variation=statistics.pstdev(gaps) / statistics.fmean(gaps))       # 1: Poisson
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--out", help="default: the first name")
    args = parser.parse_args()
    folder, table = config.path("results") / "load", []
    for name in args.names:
        for point in sorted(Path(folder / name).glob("*/point.json")):
            info = json.loads(point.read_text(encoding="utf-8"))
            table.append({"name": name, "point": info["name"],
                          "concurrency": info.get("concurrency"), "rate": info.get("rate"),
                          **summarize(config.read_jsonl(point.parent / "requests.jsonl"),
                                      config.read_jsonl(point.parent / "metrics.jsonl"), info.get("concurrency", 1))})
    if not table:
        raise SystemExit(f"no finished load points under {folder} for {args.names}")
    file = folder / f"{args.out or args.names[0]}.csv"
    with open(file, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
        writer.writeheader()
        writer.writerows(table)
    print("| Run | Point | " + " | ".join(label for _, label, _ in SHOWN) + " |")
    print("|---|---|" + "---|" * len(SHOWN))
    for row in table:
        cells = [format(row[key], spec) if row.get(key) is not None else "-" for key, _, spec in SHOWN]
        print(f"| {row['name']} | {row['point']} | " + " | ".join(cells) + " |"
              + (f"  {row['note']}" if "note" in row else ""))
        if row["failed"]:
            print(f"   {row['failed']} of {row['requests']} requests failed")
    print(f"\n{file}")


if __name__ == "__main__":
    main()
