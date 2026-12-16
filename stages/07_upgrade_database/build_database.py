"""
The upgrade database: for every NVFP4 unit of the baseline, how much KL it removes when it alone runs in FP8; and
whether those gains add up when units are upgraded together.

  python stages/07_upgrade_database/build_database.py --checkpoint <checkpoints>/b_star            every unit, one by one
  python stages/07_upgrade_database/build_database.py --checkpoint <checkpoints>/b_star --random-sets 20
  python stages/07_upgrade_database/build_database.py --checkpoint <checkpoints>/b_star --recipes allocation_05.yaml ...

The baseline runs in the BF16 model with the checkpoint's exact weights and activation scales. lm_head in NVFP4 is
measured too: a cost, not a gain. --random-sets measures random sets of 5 to 40 units and compares each with the sum of
its units' single gains. --recipes does the same for recipe files, such as the ones stages/08_allocation writes.

Scored on a subset: per stratum, a fixed random third of the tokens (--fraction). Host memory: tokens x hidden size x 2
bytes per cached layer boundary. Writes <results>/upgrades/{units,random_sets,recipes}.jsonl, and resumes where it
stopped; use another --out for another baseline or subset. GPU, quantization image.
"""

import argparse
import json
import random
from pathlib import Path

from llmopt import config, model as hf
from llmopt.data import read_records
from llmopt.fq import upgrade
from llmopt.fq.units import units_for_model
from llmopt.scoring import noise_floor
from llmopt.upgrades import Rows, UpgradeMeter, stratified_subset, tokens


def single_units(meter, args, rows, floor):
    baseline, done = meter.baseline, {(r["unit"], r["scheme"]) for r in rows.rows}
    plan = [(u, args.fp8) for u, s in baseline.scheme.items()
            if s == "nvfp4" and baseline.units[u]["block"] in upgrade.DECODER_BLOCKS]
    plan.sort(key=lambda p: (baseline.units[p[0]]["layer_idx"], p[0]))
    if "lm_head" not in baseline.scheme:
        plan.append(("lm_head", "nvfp4"))
    plan = [p for p in plan if p not in done and (not args.units or p[0] in args.units)]
    for k, (unit, scheme) in enumerate(plan, 1):
        result = meter.measure({unit: scheme})
        rows.add({"unit": unit, "scheme": scheme, "block": baseline.units[unit]["block"],
                  "layer": baseline.units[unit]["layer_idx"], **result})
        print(f"   [{k}/{len(plan)}] {unit:24s} {scheme:11s} removes {result['delta_kl'] / floor:+6.2f} noise floors "
              f"({result['seconds']:.0f} s)", flush=True)


def sets_together(meter, sets, singles, rows, floor):
    """Measures each {name: {unit: scheme}} with its units switched together, next to the sum of their single gains."""
    from scipy.stats import spearmanr
    done = {r["name"] for r in rows.rows}
    for name, units in sets.items():
        if name not in done:
            result = meter.measure(units)
            gains = [singles.get(item) for item in units.items()]
            rows.add({"name": name, "units": units, **result,
                      "sum_of_singles": sum(gains) if None not in gains else None})
        row = next(r for r in rows.rows if r["name"] == name)
        predicted = "" if row["sum_of_singles"] is None else f", sum of singles {row['sum_of_singles'] / floor:6.1f}"
        print(f"   {name:24s} {len(units):3d} units: removes {row['delta_kl'] / floor:+6.1f} floors{predicted}; KL is "
              f"{row['weighted_mean_kl'] / meter.base['weighted_mean_kl']:.2f} x the baseline's", flush=True)
    pairs = [(r["delta_kl"], r["sum_of_singles"]) for r in rows.rows if r["name"] in sets and r["sum_of_singles"]]
    if len(pairs) >= 5:
        print(f"Spearman's rho, measured against summed gains: {spearmanr(*zip(*pairs)).statistic:.2f}. From 0.8 on, "
              "ranking units by their single gains is safe, even if the sums overestimate what a set removes.")


def recipe_units(file, baseline):
    """The units a recipe changes from the baseline."""
    return {u: s for u, s in config.load_config(file)["units"].items() if s != baseline.scheme.get(u, "bf16")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="the NVFP4 baseline (default: round-to-nearest from the BF16 weights)")
    parser.add_argument("--fp8", default="fp8_block", choices=["fp8_block", "fp8_channel"])
    parser.add_argument("--units", nargs="*", help="only these units")
    parser.add_argument("--random-sets", type=int, default=0)
    parser.add_argument("--recipes", nargs="*")
    parser.add_argument("--fraction", type=float, default=1 / 3)
    parser.add_argument("--every", type=int, default=8, help="cache the input of every n-th layer")
    parser.add_argument("--references", default=str(config.path("references")))
    results = config.path("results")
    parser.add_argument("--act-scales", default=str(results / "activations" / "act_scales.json"))
    parser.add_argument("--noise-floor", default=str(results / "kl" / "noise_floor.json"))
    parser.add_argument("--out", default=str(results / "upgrades"))
    args = parser.parse_args()
    out, weights = Path(args.out), config.stratum_weights()
    floor = noise_floor(args.noise_floor, weights)
    records = [r for r in read_records("score") if (Path(args.references) / f"{r['id']}.safetensors").exists()]
    records = stratified_subset(records, args.fraction)
    model = hf.load_model()
    hf.check_fast_kernels()
    amax = {s: v["amax"] for s, v in json.loads(Path(args.act_scales).read_text()).items()}
    baseline = upgrade.Baseline(model, units_for_model(model), config.model_path(), checkpoint=args.checkpoint,
                                act_scales=amax)
    meter = UpgradeMeter(baseline, hf.Sequences(), records, args.references, weights, args.every)
    print(f"baseline: {len(baseline.scheme)} quantized units, weighted KL {meter.base['weighted_mean_kl']:.3e} = "
          f"{meter.base['weighted_mean_kl'] / floor:.1f} noise floors on {len(records)} records "
          f"({sum(map(tokens, records)):,} tokens)", flush=True)
    stored = Rows(out / "baseline.jsonl")
    if not stored.rows:
        stored.add({"checkpoint": args.checkpoint, "noise_floor": floor, **meter.base})
    elif stored.rows[0]["record_mean_kl"] != meter.base["record_mean_kl"]:
        raise SystemExit(f"{out} holds another baseline or subset: use another --out")
    units = Rows(out / "units.jsonl")
    if not args.random_sets and not args.recipes:
        single_units(meter, args, units, floor)
    singles = {(r["unit"], r["scheme"]): r["delta_kl"] for r in units.rows}
    if args.random_sets:
        eligible, rng = sorted(u for u, s in singles if s == args.fp8), random.Random(0)
        if len(eligible) < 40:
            raise SystemExit("--random-sets needs the single units first")
        sets = {f"random {i}": {u: args.fp8 for u in sorted(rng.sample(eligible, rng.randint(5, 40)))}
                for i in range(args.random_sets)}
        sets_together(meter, sets, singles, Rows(out / "random_sets.jsonl"), floor)
    if args.recipes:
        sets = {Path(f).stem: recipe_units(f, baseline) for f in args.recipes}
        sets_together(meter, sets, singles, Rows(out / "recipes.jsonl"), floor)
    baseline.close()
    config.write_record(out, "build_database", records=len(records))


if __name__ == "__main__":
    main()
