"""
Chooses which units run in FP8 for a latency budget, and writes each choice as a recipe file.

  python stages/08_allocation/allocate.py --budgets 2 5 10 20
  python stages/08_allocation/allocate.py --reference          with the tables this repository ships (CPU only)

Units are ranked by KL removed (stages/07) per millisecond added to a request (stages/06), and each budget takes the
longest prefix of that ranking that fits. lm_head goes to NVFP4 in every recipe: at one request at a time it saves more
than any single FP8 unit costs (--lm-head bf16 keeps it).
A budget is a percentage of the request time of the recipe without FP8 units, B**: NVFP4 everywhere, lm_head included. Time
that checkpoint too if you can (allocation_00.yaml is its recipe; then --fixed-length-lm-head). Otherwise its time is
estimated from B*'s and from the layer timings. The last column compares with B*, whose lm_head is BF16.
The KL a set really removes is smaller than the sum shown here: measure the recipes together with
stages/07_upgrade_database/build_database.py --recipes, then build one with stages/09_build.
Writes <results>/allocation/ranking.csv and allocation_<budget>.yaml.
"""

import argparse
import csv
from pathlib import Path

import yaml

from llmopt import config, latency
from llmopt.fq.units import base_units


def read_gains(file, variant):
    """{unit: KL removed by upgrading it alone} from units.jsonl or the shipped units.csv."""
    file = Path(file)
    if file.suffix == ".csv":
        with open(file, encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
    else:
        rows = config.read_jsonl(file)
    return {r["unit"]: float(r["delta_kl"]) for r in rows if r["scheme"] == variant}


def ranking(gains, units, costs, request_ms):
    """Units that remove KL, best KL per millisecond first, with the running cost of the prefix."""
    rows = []
    for unit, gain in gains.items():
        shape = (units[unit]["N"], units[unit]["K"])
        ms = costs.request_ms(shape, costs.variant, "nvfp4")
        if gain > 0 and ms > 0:
            rows.append({"unit": unit, "kl_removed": gain, "ms": ms, "kl_per_ms": gain / ms})
    rows.sort(key=lambda r: -r["kl_per_ms"])
    total = 0.0
    for row in rows:
        total += row["ms"]
        row["cost_pct"] = 100 * total / request_ms
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--budgets", type=float, nargs="*", default=[2, 5, 10, 20])
    parser.add_argument("--variant", default="fp8_block", choices=["fp8_block", "fp8_channel"])
    parser.add_argument("--lm-head", default="nvfp4", choices=["nvfp4", "bf16"])
    parser.add_argument("--reference", action="store_true", help="read the tables in reference/")
    parser.add_argument("--gains")
    parser.add_argument("--timings")
    parser.add_argument("--fixed-length", help="B*'s stages/10_single_request/fixed_length.py result")
    parser.add_argument("--fixed-length-lm-head", help="the same for B**; default: fixed_b_star_star.json, if it exists")
    parser.add_argument("--out", default=str(config.path("results") / "allocation"))
    args = parser.parse_args()
    results, shipped = config.path("results"), config.home() / "reference"
    defaults = ((shipped / "unit_gains.csv", shipped / "layer_timings.csv", shipped / "fixed_length_b_star.json",
                 shipped / "fixed_length_b_star_star.json") if args.reference else
                (results / "upgrades" / "units.jsonl", results / "latency" / "layer_timings.csv",
                 results / "latency" / "fixed_b_star.json", results / "latency" / "fixed_b_star_star.json"))
    given = (args.gains, args.timings, args.fixed_length, args.fixed_length_lm_head)
    gains_file, timings, fixed, fixed_lm_head = (Path(g or d) for g, d in zip(given, defaults))
    application = config.load_config("application.yaml")
    costs = latency.CostModel(timings, application)
    costs.variant = args.variant
    model = config.load_config("model.yaml")
    units = {u["unit_id"]: u for u in base_units()}
    b_star_ms = request_ms = 1000 * latency.request_time(fixed, application)
    if args.lm_head == "nvfp4" and (args.fixed_length_lm_head or fixed_lm_head.is_file()):
        request_ms, source = 1000 * latency.request_time(fixed_lm_head, application), "measured"
    elif args.lm_head == "nvfp4":
        head = (units["lm_head"]["N"], units["lm_head"]["K"])
        request_ms, source = b_star_ms - costs.request_ms(head, "bf16", "nvfp4", decode_only=True), "estimated"
    else:
        source = "measured"
    gains = read_gains(gains_file, args.variant)
    rows = ranking(gains, units, costs, request_ms)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "ranking.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} of {len(gains)} units remove KL. Without FP8 units a request takes {request_ms / 1000:.2f} s "
          f"({source}); B* takes {b_star_ms / 1000:.2f} s")
    print(f"{'budget':>7s} {'units':>6s} {'attention':>10s} {'GDN':>5s} {'MLP':>5s} {'FP8 cost':>9s} {'against B*':>11s}")
    for budget in args.budgets:
        chosen = [r for r in rows if r["cost_pct"] <= budget]
        blocks = [units[r["unit"]]["block"] for r in chosen]
        cost = chosen[-1]["cost_pct"] if chosen else 0.0
        schemes = {u: "nvfp4" if v["default_scheme"] == "nvfp4" else "bf16" for u, v in units.items()
                   if v["block"] not in ("vision", "mtp")}
        schemes.update({r["unit"]: args.variant for r in chosen}, lm_head=args.lm_head)
        recipe = {"name": f"allocation +{budget:g}%", "architecture": "Qwen3_5ForConditionalGeneration",
                  "reference_model": {"id": model["id"], "revision": model.get("revision")}, "units": schemes}
        file = out / f"allocation_{budget:04.1f}.yaml".replace(".0.yaml", ".yaml")
        file.write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
        print(f"{budget:6g}% {len(chosen):6d} {blocks.count('full_attention'):10d} {blocks.count('gdn'):5d} "
              f"{blocks.count('mlp'):5d} {cost:+8.1f}% {100 * (request_ms * (1 + cost / 100) / b_star_ms - 1):+10.1f}%  {file.name}")
    config.write_record(out, "allocate", gains=str(gains_file), timings=str(timings), fixed_length=str(fixed))


if __name__ == "__main__":
    main()
