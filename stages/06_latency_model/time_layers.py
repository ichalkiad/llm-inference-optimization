"""
Times every unit shape of the model in every format, and prints what one request pays for FP8 instead of NVFP4.

  python stages/06_latency_model/time_layers.py                 GPU, serving image, no server running
  python stages/06_latency_model/time_layers.py --analyze       the cost model from an existing table, CPU only
  python stages/06_latency_model/time_layers.py --analyze --table reference/layer_timings.csv

Decode runs at M = 1 (2 and 4: verification of speculative tokens), prefill in chunks of up to 8,192 tokens. The INT4
weight-only format (w4a16) is a check: it must be slower than NVFP4 in prefill. Writes <results>/latency/
layer_timings.csv. llmopt/latency.py explains the measurement and the cost model.
"""

import argparse
import csv
from pathlib import Path

from llmopt import config, latency
from llmopt.fq.units import units_for_checkpoint


def unit_shapes(units):
    """{(N, K): {"units": count, "names", "decode_only"}} of the NVFP4 decoder units and lm_head."""
    shapes = {}
    for unit in units:
        if unit["default_scheme"] == "nvfp4" or unit["block"] == "lm_head":
            entry = shapes.setdefault((unit["N"], unit["K"]), {"units": 0, "names": set(),
                                                               "decode_only": unit["block"] == "lm_head"})
            entry["units"] += 1
            entry["names"].add(unit["unit_id"].split(".")[-1])
    return shapes


def analyze(table, units):
    model = latency.CostModel(table, config.load_config("application.yaml"))
    print(f"{'N x K':>15s} {'units':>5s} {'FP8 block, ms per request':>26s} {'FP8 channel':>12s}  units in it")
    for shape, info in sorted(unit_shapes(units).items()):
        names = ", ".join(sorted(info["names"]))
        if info["decode_only"]:
            gain = model.request_ms(shape, "bf16", "nvfp4", decode_only=True)
            print(f"{shape[0]:7d} x {shape[1]:5d} {info['units']:5d}   {names}: NVFP4 instead of BF16 saves {gain:.0f} ms")
            continue
        block, channel = (model.request_ms(shape, v, "nvfp4") for v in ("fp8_block", "fp8_channel"))
        print(f"{shape[0]:7d} x {shape[1]:5d} {info['units']:5d} {block:26.1f} {channel:12.1f}  {names}")
        times = model.times.get((*shape, "w4a16"))
        if times and times[8192] <= model.times[(*shape, "nvfp4")][8192]:
            print("   CHECK: INT4 weight-only is not slower than NVFP4 here; NVFP4 may not run its fast kernel")
    decoder = [u for u in units if u["default_scheme"] == "nvfp4"]
    best, totals = model.best_fp8(decoder)
    print(f"all {len(decoder)} decoder units in FP8: " + ", ".join(f"{v} +{t:.0f} ms" for v, t in totals.items())
          + f" per request; use {best}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--analyze", action="store_true")
    parser.add_argument("--table", default=str(config.path("results") / "latency" / "layer_timings.csv"))
    parser.add_argument("--schemes", nargs="*", default=list(latency.SCHEMES), choices=latency.SCHEMES)
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=[*latency.DECODE_M, *latency.PREFILL_M])
    parser.add_argument("--calls", type=int, default=500, help="calls per trial")
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    path, table = config.model_path(), Path(args.table)
    units = units_for_checkpoint(path)
    if not args.analyze:
        before, rows = latency.gpu_state(), []
        for row in latency.measure(unit_shapes(units), args.schemes, args.batch_sizes, path, args.calls, args.trials):
            rows.append(row)
            print(f"   {row['N']:6d} x {row['K']:5d} {row['scheme']:11s} M={row['M']:5d} {row['us']:9.1f} us "
                  f"({row['implementation']} {row['kernel']})", flush=True)
        table.parent.mkdir(parents=True, exist_ok=True)
        with open(table, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        config.write_record(table.parent, table.stem, gpu_before=before, gpu_after=latency.gpu_state())
    analyze(table, units)


if __name__ == "__main__":
    main()
