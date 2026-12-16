"""
Is NVFP4 worth it for a small projection? Times a unit in NVFP4 and BF16 as vLLM runs it.

  python stages/04_diagnosis/small_projection_bench.py [--unit L00.gdn.in_proj_ba]

NVFP4 quantizes the activations on every call. For a matrix with few outputs that costs more than the smaller multiply
saves, so in_proj_ba (96 outputs) stays BF16. GPU, serving image, no server running.
"""

import argparse

from llmopt import config, latency
from llmopt.fq.units import units_for_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--unit", default="L00.gdn.in_proj_ba")
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=[*latency.DECODE_M, *latency.PREFILL_M])
    args = parser.parse_args()
    path = config.model_path()
    unit = next((u for u in units_for_checkpoint(path) if u["unit_id"] == args.unit), None)
    if unit is None:
        raise SystemExit(f"no unit {args.unit} (stages/04_diagnosis/derive_units.py lists them)")
    times = {}
    for row in latency.measure({(unit["N"], unit["K"]): {}}, ("bf16", "nvfp4"), args.batch_sizes, path,
                               max_copies=1024):      # small weights: many copies to exceed the L2 cache
        times.setdefault(row["M"], {})[row["scheme"]] = row["us"]
    print(f"{args.unit}: {unit['N']} x {unit['K']}\n{'M':>6s} {'BF16 us':>10s} {'NVFP4 us':>10s} {'NVFP4/BF16':>11s}")
    for m, t in sorted(times.items()):
        print(f"{m:6d} {t['bf16']:10.1f} {t['nvfp4']:10.1f} {t['nvfp4'] / t['bf16']:11.2f}")


if __name__ == "__main__":
    main()
