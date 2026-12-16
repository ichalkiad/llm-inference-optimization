"""
Compares two latency.py runs prompt by prompt.

  python stages/10_single_request/compare.py no_speculation mtp4

Time per token (TPOT) and time to first token (TTFT) as the median of the per-prompt ratios, with a 95% bootstrap
interval. Outputs are also compared: identical token ids mean the second setting did not change the numerics at all.
"""

import argparse
import statistics

from llmopt import config
from llmopt.stats import bootstrap_interval


def load(name):
    """{prompt: its first request}; the runs with a bypassed prefix cache are left out."""
    rows = {}
    for row in config.read_jsonl(config.path("results") / "latency" / f"prompts_{name}.jsonl"):
        if row["prefix_cache"] == "reused":
            rows.setdefault(row["id"], row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    args = parser.parse_args()
    a, b = load(args.baseline), load(args.candidate)
    shared = sorted(set(a) & set(b))
    if not shared:
        raise SystemExit("the two runs share no prompt")
    print(f"{args.candidate} against {args.baseline}, {len(shared)} prompts")
    for metric, name in (("tpot_ms", "TPOT"), ("ttft_s", "TTFT")):
        ratios = [b[i][metric] / a[i][metric] for i in shared if a[i][metric] and b[i][metric]]
        low, high = bootstrap_interval(statistics.median, ratios)
        print(f"   {name}: x{statistics.median(ratios):.3f} [{low:.3f}, {high:.3f}]")
    lengths = [sum(r[i]["output_tokens"] for i in shared) for r in (a, b)]
    same = sum(a[i]["output_token_ids"] == b[i]["output_token_ids"] for i in shared)
    print(f"   output tokens in all: {lengths[0]:,} -> {lengths[1]:,}; identical outputs: {same} of {len(shared)}")


if __name__ == "__main__":
    main()
