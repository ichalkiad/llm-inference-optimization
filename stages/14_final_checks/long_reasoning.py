"""
Does the quantized model hold up on long reasoning? AIME 2024 and 2025 with sampling and the full context, several passes.

  for i in 1 2 3 4; do
    python stages/01_evaluation/run_benchmarks.py --name my_model_aime$i --tasks aime24 aime25 --sampled --seed $i \\
        --max-tokens 0 --concurrency 16
  done                                                   the same for the BF16 model, then:
  python stages/14_final_checks/long_reasoning.py --model my_model_aime{1..4} --baseline bf16_aime{1..4}

The interval resamples the problems, then each model's passes within a problem. With 60 problems it is several points
wide: report it as a diagnostic, not as a gate. Look at how many answers the context cut off before reading an accuracy:
they count as wrong in both models.
"""

import argparse
import statistics

import numpy as np

from llmopt import config

TASKS = ("aime24", "aime25")


def load(runs):
    """({problem: [0/1 per pass]}, [rows])"""
    problems, rows = {}, []
    for run in runs:
        for task in TASKS:
            file = config.path("results") / "eval" / run / f"{task}.jsonl"
            if not file.exists():
                raise SystemExit(f"{file} not found")
            for row in config.read_jsonl(file):
                problems.setdefault(row["id"], []).append(row["correct"])
                rows.append({**row, "task": task})
    return problems, rows


def paired_interval(a, b, draws=10000, seed=0):
    """Mean over problems of (a's mean - b's mean) over the passes, with a 95% two-level bootstrap interval."""
    shared, rng = sorted(set(a) & set(b)), np.random.default_rng(seed)
    means = []
    for side in (a, b):                              # draws x problems: the mean of resampled passes
        columns = [rng.binomial(len(side[p]), statistics.fmean(side[p]), draws) / len(side[p]) for p in shared]
        means.append(np.stack(columns, axis=1))
    picks = rng.integers(0, len(shared), (draws, len(shared)))
    sampled = np.empty(draws)
    for i in range(draws):                           # every pick of a problem resamples its passes anew
        rows = rng.integers(0, draws, len(shared))
        sampled[i] = (means[0][rows, picks[i]] - means[1][rows, picks[i]]).mean()
    point = statistics.fmean(statistics.fmean(a[p]) - statistics.fmean(b[p]) for p in shared)
    return point, *np.quantile(sampled, (0.025, 0.975)), len(shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", required=True)
    parser.add_argument("--baseline", nargs="+", required=True)
    args = parser.parse_args()
    sides = {"model": load(args.model), "baseline": load(args.baseline)}
    print(f"{'':10s} {'correct':>8s} {'AIME24':>7s} {'AIME25':>7s} {'cut off':>12s} {'ever solved':>12s} {'always':>7s} "
          f"{'tokens p50':>11s}")
    for name, (problems, rows) in sides.items():
        share = [100 * statistics.fmean(r["correct"] for r in rows if r["task"] in tasks)
                 for tasks in (TASKS, TASKS[:1], TASKS[1:])]
        cut = sum(r["finish_reason"] == "length" for r in rows)
        print(f"{name:10s} {share[0]:7.1f}% {share[1]:6.1f}% {share[2]:6.1f}% {cut:5d} of {len(rows):3d} "
              f"{sum(map(any, problems.values())):5d} of {len(problems)} {sum(map(all, problems.values())):7d} "
              f"{statistics.median(r['output_tokens'] for r in rows):11,.0f}")
    point, low, high, count = paired_interval(sides["model"][0], sides["baseline"][0])
    print(f"model - baseline: {100 * point:+.1f} pp [{100 * low:+.1f}, {100 * high:+.1f}] (95%, {count} problems)")


if __name__ == "__main__":
    main()
