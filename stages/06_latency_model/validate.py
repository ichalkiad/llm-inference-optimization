"""
Checks the cost model against a server, before the allocation relies on it.

  python stages/06_latency_model/validate.py --baseline fixed_b_star.json --fp8 fixed_all_fp8.json

Both files come from stages/10_single_request/fixed_length.py (a path, or a name in <results>/latency): the NVFP4
baseline, and a checkpoint with every decoder unit in FP8 (for Qwen3.8-27B: Qwen/Qwen3.8-27B-FP8, block scales).
1. Time to first token + output tokens x time per token must give the measured request time within 5%.
2. The predicted extra time with every unit in FP8 must match the measured difference within 15%. If it does not, vLLM
   runs other kernels or fusions than the layer benchmark.
Exit code 1 if a check fails.
"""

import argparse
import json
import sys
from pathlib import Path

from llmopt import config, latency
from llmopt.fq.units import base_units


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--fp8", required=True)
    parser.add_argument("--variant", default="fp8_block", choices=["fp8_block", "fp8_channel"])
    parser.add_argument("--table", default=str(config.path("results") / "latency" / "layer_timings.csv"))
    args = parser.parse_args()
    folder = config.path("results") / "latency"
    args.baseline, args.fp8 = (Path(f) if Path(f).is_file() else folder / f for f in (args.baseline, args.fp8))
    application, passed = config.load_config("application.yaml"), True
    for case, c in json.loads(args.baseline.read_text())["cases"].items():
        predicted = c["ttft_s"] + c["output_tokens"] * c["tpot_ms"] / 1000
        error = predicted / c["e2e_s"] - 1
        passed &= abs(error) <= 0.05
        print(f"   {case:12s} TTFT + tokens x TPOT = {predicted:6.2f} s, measured {c['e2e_s']:6.2f} s ({error:+.1%})")
    units = [u for u in base_units() if u["default_scheme"] == "nvfp4"]
    predicted = latency.CostModel(args.table, application).best_fp8(units)[1][args.variant] / 1000
    measured = latency.request_time(args.fp8, application) - latency.request_time(args.baseline, application)
    error = predicted / measured - 1
    passed &= abs(error) <= 0.15
    print(f"   every unit in FP8: predicted {predicted:+.2f} s per request, measured {measured:+.2f} s ({error:+.1%})")
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
