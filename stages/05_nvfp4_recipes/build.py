"""
Builds an NVFP4 checkpoint with llm-compressor, to compare recipes: round-to-nearest, or GPTQ.

  python stages/05_nvfp4_recipes/build.py --method rtn  --name rtn
  python stages/05_nvfp4_recipes/build.py --method gptq --name gptq
  python stages/05_nvfp4_recipes/build.py --method rtn  --name smooth_rtn --base <checkpoints>/smoothed_bf16

Both quantize every Linear of the decoder layers except the small in_proj_a/b; lm_head, the vision encoder and the MTP
draft layer stay BF16. Calibration records come from stages/02. The corrections this architecture needs are in
llmopt/llmc_patches.py. GPTQ counts a prefix that several records repeat once in its Hessians, and calibrates each
layer on the outputs of the already rewritten layers; round-to-nearest changes no weight during calibration, so it
skips that second pass.

The recipe the tutorial continues with, round-to-nearest with Four Over Six block scales, is a function of the BF16
weights and the activation scales alone and does not need llm-compressor:
  python stages/09_build/apply_recipe.py --recipe configs/recipe_nvfp4.yaml --name b_star

GPU, quantization image. Writes <checkpoints>/<name>/ and checks it; exit code 1 if a check fails.
"""

import argparse
import json
import sys
import time

import torch

from llmopt import checkpoint, config, llmc_patches, model as hf
from llmopt.data import read_records
from llmopt.fq.units import units_for_checkpoint

TARGETS = [r"re:.*mlp\.(gate|up|down)_proj$", r"re:.*self_attn\.(q|k|v|o)_proj$",
           r"re:.*linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"]
IGNORE = ["re:.*visual.*", "lm_head", "re:.*embed_tokens", "re:.*in_proj_a$", "re:.*in_proj_b$", r"re:^mtp\..*"]
REQUIRED = {"rtn": ("quantized_modules", "rest_bit_identical", "fused_scales_shared",
                    "weights_equal_fake_quantization"),
            "gptq": ("quantized_modules", "rest_bit_identical", "fused_scales_shared")}


def modifier(method):
    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier
    common = {"targets": TARGETS, "ignore": IGNORE, "scheme": "NVFP4"}
    if method == "rtn":
        return QuantizationModifier(**common)
    return GPTQModifier(**common, block_size=128, dampening_frac=0.01, actorder=None)


def build(method, base, out, limit):
    from llmcompressor import oneshot
    model, sequences = hf.load_model(base), hf.Sequences(base)
    hf.check_fast_kernels()
    records = read_records("calib", limit=limit)
    loader = torch.utils.data.DataLoader(records, batch_size=1, shuffle=False, collate_fn=lambda batch:
                                         hf.language_inputs(model, sequences.inputs(batch[0], "cuda")[0]))
    masks = llmc_patches.prefix_masks(records) if method == "gptq" else None
    started = time.time()
    with llmc_patches.applied(token_masks=masks):
        oneshot(model=model, dataset=loader, recipe=modifier(method), pipeline="sequential",
                sequential_targets=["Qwen3_5DecoderLayer"], num_calibration_samples=len(records),
                propagate_error=method == "gptq")
    print(f"calibrated on {len(records)} records in {(time.time() - started) / 60:.1f} min", flush=True)
    model.save_pretrained(str(out), save_compressed=True)
    checkpoint.copy_nonweight(base, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, choices=sorted(REQUIRED))
    parser.add_argument("--name", required=True)
    parser.add_argument("--base", help="the BF16 checkpoint (default: configs/model.yaml), e.g. a smoothed one")
    parser.add_argument("--limit", type=int, help="calibration records per stratum")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    base, out = config.model_path(args.base), config.path("checkpoints") / args.name
    if not args.check_only:
        if out.exists():
            raise SystemExit(f"{out} exists: remove it or choose another --name")
        build(args.method, base, out, args.limit)
    units = units_for_checkpoint(base)
    schemes = {u["unit_id"]: "nvfp4" for u in units if u["default_scheme"] == "nvfp4"}
    scales = config.path("results") / "activations" / "act_scales.json"
    amax = {s: v["amax"] for s, v in json.loads(scales.read_text()).items()} if scales.exists() else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = checkpoint.check_nvfp4(out, base, units, schemes, amax, device)
    for name, value in results.items():
        print(f"   {name}: {value}{'' if name in REQUIRED[args.method] else ' (reported only)'}")
    passed = all(results.get(name) for name in REQUIRED[args.method])
    config.write_record(out, "build", method=args.method, base=str(base), checks=results)
    print("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
