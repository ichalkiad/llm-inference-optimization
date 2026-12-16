"""
Scores fake-quantized configurations against the BF16 reference: minutes per configuration, no checkpoint built.

  python stages/03_kl_proxy/score_recipe.py configs/ablations/block_types.yaml
  python stages/03_kl_proxy/score_recipe.py --recipe configs/recipe.yaml

A configuration file has a name and a list "configs" of {name, set: [selectors]} (llmopt/scoring.py explains the
selectors). --recipe scores one recipe file as a single configuration; NVFP4 weights are then plain round-to-nearest,
without Four Over Six. NVFP4 needs the activation scales of stages/04_diagnosis/activation_stats.py.
Results: <results>/kl/<name>.jsonl, one row per configuration. Configurations already there are skipped.
"""

import argparse
import json
from pathlib import Path

from llmopt import config, model as hf
from llmopt.data import read_records
from llmopt.fq.units import units_for_model
from llmopt.scoring import Scorer, build_assignment, noise_floor


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("configurations", nargs="?")
    source.add_argument("--recipe")
    parser.add_argument("--model", help='another BF16 checkpoint, e.g. a smoothed one, with its own --act-scales; '
                                        '"tiny" for tests')
    results = config.path("results")
    parser.add_argument("--act-scales", default=str(results / "activations" / "act_scales.json"))
    parser.add_argument("--references", default=str(config.path("references")))
    parser.add_argument("--out", default=str(results / "kl"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--strata", nargs="*")
    parser.add_argument("--limit", type=int, help="records per stratum")
    parser.add_argument("--only", nargs="*", help="configuration names to run")
    parser.add_argument("--save-positions", action="store_true", help="also store KL and flip per position")
    args = parser.parse_args()
    if args.recipe:
        units = config.load_config(args.recipe)["units"]
        name = Path(args.recipe).stem
        spec = {"name": name, "configs": [{"name": name, "set": [
            {"units": [u for u, s in units.items() if s == scheme], "scheme": scheme}
            for scheme in sorted(set(units.values()) - {"bf16"})]}]}
    else:
        spec = config.load_config(args.configurations)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"{spec['name']}.jsonl"
    rows = config.read_jsonl(file) if file.exists() else []
    todo = [c for c in spec["configs"] if c["name"] not in {r["name"] for r in rows}
            and (not args.only or c["name"] in args.only)]

    weights = config.stratum_weights()
    model = hf.load_model(args.model, args.device)
    units = units_for_model(model)
    scales = Path(args.act_scales)
    amax = {s: v["amax"] for s, v in json.loads(scales.read_text()).items()} if scales.exists() else None
    records = [r for r in read_records("score", args.strata, args.limit)
               if (Path(args.references) / f"{r['id']}.safetensors").exists()]
    if not records:
        raise SystemExit("no scoring record has a reference: run reference.py cache")
    scorer = Scorer(model, hf.Sequences(args.model), records, args.references, weights)
    print(f"{spec['name']}: {len(todo)} configurations, {len(records)} records", flush=True)
    for item in todo:
        assignment = build_assignment(units, item.get("set", []))
        positions = {} if args.save_positions else None
        row = {"name": item["name"], "units": len(assignment),
               **scorer.score(assignment, amax, units, positions)}
        rows.append(row)
        with open(file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        if positions is not None:
            from safetensors.torch import save_file
            save_file(positions, str(out / f"{spec['name']}_{item['name']}_positions.safetensors"))
    config.write_record(out, spec["name"], records=len(records))

    floor_file = results / "kl" / "noise_floor.json"
    floor = noise_floor(floor_file, weights) if floor_file.exists() else None
    print(f"{'configuration':28s} {'units':>5s} {'weighted KL':>12s} {'x floor':>8s} {'flips':>7s}")
    for r in rows:
        positions = sum(s["positions"] for s in r["strata"].values())
        flips = sum(s["flip_rate"] * s["positions"] for s in r["strata"].values()) / positions
        relative = f"{r['weighted_mean_kl'] / floor:8.1f}" if floor else f"{'-':>8s}"
        print(f"{r['name']:28s} {r['units']:5d} {r['weighted_mean_kl']:12.3e} {relative} {flips:7.2%}")


if __name__ == "__main__":
    main()
