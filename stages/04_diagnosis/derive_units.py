"""
Lists the quantization units of the model: one unit per matrix multiplication vLLM runs. Layers that vLLM fuses into
one matrix (q/k/v, gate/up, ...) are one unit and must share one NVFP4 global scale.

  python stages/04_diagnosis/derive_units.py [--model <folder or id>] [--out units.yaml]

Reads config.json and the safetensors headers only: no weights, no GPU. For another architecture, first change FUSED,
classify(), input_site() and default_scheme() in llmopt/fq/units.py: this script fails where they do not fit.
"""

import argparse
import collections
from pathlib import Path

import yaml

from llmopt import config
from llmopt.fq.units import units_for_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model")
    parser.add_argument("--out", help="also write the list as YAML")
    args = parser.parse_args()
    units = units_for_checkpoint(config.model_path(args.model))
    groups = collections.defaultdict(list)
    for unit in units:
        name = unit["unit_id"].split(".")[-1] if unit["block"] in ("full_attention", "gdn", "mlp") else unit["block"]
        groups[(unit["block"], name, unit["default_scheme"])].append(unit)
    print(f"{'block':16s} {'unit':14s} {'count':>5s} {'N x K':>16s} {'B params':>9s}  scheme in an all-NVFP4 recipe")
    for (block, name, scheme), members in sorted(groups.items()):
        shapes = {f"{u['N']} x {u['K']}" for u in members}
        print(f"{block:16s} {name:14s} {len(members):5d} {shapes.pop() if len(shapes) == 1 else 'several':>16s} "
              f"{sum(u['params'] for u in members) / 1e9:9.2f}  {scheme}")
    if args.out:
        Path(args.out).write_text(yaml.safe_dump(units, sort_keys=False, width=120), encoding="utf-8")


if __name__ == "__main__":
    main()
