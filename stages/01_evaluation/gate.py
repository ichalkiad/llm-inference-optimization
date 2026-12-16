"""
Is the quantized model equivalent to the BF16 model? A paired comparison, item by item, against configs/gate.yaml.

  python stages/01_evaluation/gate.py --model my_model_run1 my_model_run2 --baseline bf16_run1 bf16_run2
  python stages/01_evaluation/gate.py --scores reference/benchmark_runs.csv \\
      --model RC1_run1 --baseline BF16_run1          (runs stored as columns of a CSV, one row per item)

Every item is scored by the mean over a model's runs, and the difference is taken on the same item. Passes if
1. all tasks pooled: the 90% interval of the difference lies within the margin, and
2. each task alone: the lower end of its interval is above the floor.
Before any quantized model, check the gate on BF16 against itself: it should pass. Only items that every run answered
count. With one run a side the exact McNemar p-value is also shown (b: lost, c: gained). Exit code 1 if the gate fails.
"""

import argparse
import sys

from llmopt import config
from llmopt.eval.results import item_scores, runs_from_csv, runs_from_folders
from llmopt.stats import mcnemar_exact_p, paired_difference


def row(label, r, verdict=""):
    print(f"{label:14s} {r['n']:6,d} {r['delta_pp']:+8.2f}   [{r['low_pp']:+.2f}, {r['high_pp']:+.2f}]  {verdict}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", nargs="+", required=True, help="runs of the quantized model")
    parser.add_argument("--baseline", nargs="+", required=True, help="runs of the BF16 model")
    parser.add_argument("--scores", help="a CSV with the runs as columns")
    parser.add_argument("--rules", default="gate.yaml")
    args = parser.parse_args()
    rules, names = config.load_config(args.rules), args.model + args.baseline
    table = runs_from_csv(args.scores, names) if args.scores else runs_from_folders(names)
    missing = [t for t in rules["tasks"] if t not in table]
    if missing:
        raise SystemExit(f"tasks of {args.rules} without results: {missing}")
    print(f"{'task':14s} {'items':>6s} {'diff, pp':>8s}   90% interval")
    pooled, passed = ([], []), True
    for task, rule in rules["tasks"].items():
        scores = item_scores(table[task], args.model, args.baseline)
        for side, values in zip(pooled, scores):
            side.extend(values)
        result = paired_difference(*scores)
        ok = result["low_pp"] > -rule["floor_pp"]
        passed &= ok
        row(task, result, f"{'ok' if ok else 'FAILS'}: lower end above {-rule['floor_pp']:g} pp")
    result, margin = paired_difference(*pooled), rules["pooled_margin_pp"]
    ok = -margin < result["low_pp"] and result["high_pp"] < margin
    passed &= ok
    row("pooled", result, f"{'ok' if ok else 'FAILS'}: within +-{margin:g} pp")
    if len(args.model) == len(args.baseline) == 1:
        lost = sum(m < b for m, b in zip(*pooled))
        gained = sum(m > b for m, b in zip(*pooled))
        print(f"{'':14s} {lost} items lost, {gained} gained; exact McNemar p = {mcnemar_exact_p(lost, gained):.3f}")
    for task in rules.get("report_only", []):
        if task in table:
            scores = item_scores(table[task], args.model, args.baseline)
            if scores[0]:
                row(task, paired_difference(*scores), "reported only")
    print("GATE PASSED" if passed else "GATE FAILED")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
