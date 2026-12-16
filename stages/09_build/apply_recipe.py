"""
Builds a servable checkpoint from a BF16 model and a recipe file: the base model, or a model fine-tuned from it.

  python stages/09_build/apply_recipe.py --recipe configs/recipe.yaml --name my_model_quantized
  python stages/09_build/apply_recipe.py --recipe configs/recipe.yaml --model <fine-tuned BF16 folder> \\
      --act-scales <its act_scales.json> --name my_finetune_quantized

The recipe gives every unit a format:
  nvfp4        Four Over Six weights from the model's BF16 weights (one global scale per fused unit, each 16-value block
               scaled to 6 or to 4, whichever gives the smaller squared error), and a static activation global scale
  fp8_block    FP8 weights with one scale per 128 x 128 block; dynamic activation scales
  fp8_channel  FP8 weights with one scale per output channel; dynamic activation scales
  bf16         unchanged
Everything else (embeddings, norms, vision encoder, MTP draft layer, tokenizer, chat template) is copied bit for bit.

Activation maxima come from stages/04_diagnosis/activation_stats.py (default: the base model's). A fine-tuned model needs
its own: run that script with --model <folder> --out <dir>. The calibration records are stored as token ids, so the
fine-tune must keep the base model's tokenizer; this is checked.
CPU is enough. Writes <checkpoints>/<name>/ only if every check passes. --compare <checkpoint> also compares the result
tensor by tensor with an earlier build.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
import yaml

from llmopt import checkpoint, config
from llmopt.fq.units import units_for_checkpoint


def selected(recipe, units):
    """[(scheme, unit)] for the recipe's quantized units."""
    known, out = {u["unit_id"]: u for u in units}, []
    for unit, scheme in recipe["units"].items():
        if unit not in known:
            raise SystemExit(f"the model has no unit {unit}")
        if scheme not in ("bf16", *checkpoint.FORMAT_OF):
            raise SystemExit(f"{unit}: unknown scheme {scheme}")
        if unit == "lm_head" and scheme == "fp8_block":
            raise SystemExit("lm_head in fp8_block: vLLM 0.29 loads only per-channel scales for lm_head")
        if scheme != "bf16":
            out.append((scheme, known[unit]))
    return out


def check_model(path, recipe, plan, tensors):
    """The model must be unquantized, of the recipe's architecture, and tokenize like the base model."""
    model_config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if recipe["architecture"] not in model_config.get("architectures", []):
        raise SystemExit(f"{path} is {model_config.get('architectures')}, the recipe is for {recipe['architecture']}")
    if "quantization_config" in model_config:
        raise SystemExit(f"{path} is already quantized")
    for _, unit in plan:
        for member in unit["members"]:
            if tensors.headers[f"{member}.weight"][1]["dtype"] != "BF16":
                raise SystemExit(f"{member}.weight is not BF16")
    tokenizer = config.model_path(weights=False) / "tokenizer.json"
    if tokenizer.exists() and checkpoint.sha256(tokenizer) != checkpoint.sha256(path / "tokenizer.json"):
        raise SystemExit("tokenizer.json differs from the base model's: the calibration records do not fit this model")
    return model_config


def write(tensors, plan, amax, out, device):
    writer, unit_of, done = checkpoint.ShardWriter(out), {}, set()
    for scheme, unit in plan:
        unit_of.update({f"{m}.weight": (scheme, unit) for m in unit["members"]})
    for name in sorted(tensors):
        if name not in unit_of:
            writer.add(name, tensors[name])
            continue
        scheme, unit = unit_of[name]
        if unit["unit_id"] in done:
            continue
        done.add(unit["unit_id"])
        weights = [tensors[f"{m}.weight"].to(device) for m in unit["members"]]
        stored = checkpoint.unit_tensors(scheme, weights, amax.get(unit["input_site"]))
        for member, parts in zip(unit["members"], stored):
            for suffix, tensor in parts.items():
                writer.add(f"{member}.{suffix}", tensor.cpu())
        if len(done) % 50 == 0:
            print(f"   {len(done)}/{len(plan)} units", flush=True)
    writer.finish()


def expected_tensors(scheme, n, k):
    """{suffix: (dtype, shape)} of one quantized module."""
    if scheme == "nvfp4":
        return {"weight_packed": ("U8", [n, k // 2]), "weight_scale": ("F8_E4M3", [n, k // 16]),
                "weight_global_scale": ("F32", [1]), "input_global_scale": ("F32", [1])}
    scale = [n, 1] if scheme == "fp8_channel" else [-(-n // 128), -(-k // 128)]
    return {"weight": ("F8_E4M3", [n, k]), "weight_scale": ("BF16", scale)}


def check(out, source, plan, amax, quantization):
    """Problems found in the written checkpoint; empty if it is what the recipe says."""
    built, problems, expected = checkpoint.Tensors(out), [], set()
    groups, quantized = quantization["config_groups"].values(), set()
    for scheme, unit in plan:
        for member, (n, k) in zip(unit["members"], unit["member_shapes"]):
            quantized.add(f"{member}.weight")
            for suffix, want in expected_tensors(scheme, n, k).items():
                name = f"{member}.{suffix}"
                expected.add(name)
                entry = built.headers.get(name, (None, {}))[1]
                if (entry.get("dtype"), entry.get("shape")) != want:
                    problems.append(f"{name}: {entry.get('dtype')} {entry.get('shape')}, expected {want}")
            hits = [g["format"] for g in groups if checkpoint.matches(g["targets"], member)]
            if hits != [checkpoint.FORMAT_OF[scheme]] or checkpoint.matches(quantization["ignore"], member):
                problems.append(f"{member}: matched by config groups {hits}")
        if scheme == "nvfp4" and not problems:
            weight_scales = {float(built[f"{m}.weight_global_scale"]) for m in unit["members"]}
            input_scales = {float(built[f"{m}.input_global_scale"]) for m in unit["members"]}
            want = float(checkpoint.input_global_scale(amax[unit["input_site"]]))
            if len(weight_scales) != 1 or input_scales != {want}:
                problems.append(f"{unit['unit_id']}: global scales {weight_scales}, {input_scales}")
    unchanged = [n for n in source if n not in quantized]
    problems += [f"{n}: differs from the BF16 model" for n in unchanged
                 if n not in built or not checkpoint.same(built[n], source[n])]
    problems += [f"{n}: unexpected" for n in sorted(set(built) - expected - set(unchanged))]
    return problems


def compare(out, reference):
    """Tensor-by-tensor and config comparison with an earlier build; returns the differences."""
    a, b = checkpoint.Tensors(out), checkpoint.Tensors(reference)
    differences = [f"{n}: only in one of the two" for n in sorted(set(a) ^ set(b))]
    differences += [f"{n}: differs" for n in sorted(set(a) & set(b)) if not checkpoint.same(a[n], b[n])]
    configs = [json.loads((Path(p) / "config.json").read_text()) for p in (out, reference)]
    for c in configs:
        c["quantization_config"]["ignore"] = sorted(c["quantization_config"]["ignore"])
    if configs[0] != configs[1]:
        differences.append("config.json differs")
    print(f"compared {len(b)} tensors with {reference}: {len(differences)} differences")
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--model", help="the BF16 model (default: configs/model.yaml)")
    parser.add_argument("--act-scales", default=str(config.path("results") / "activations" / "act_scales.json"))
    parser.add_argument("--compare", help="an earlier build of the same recipe")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    path, out = config.model_path(args.model), config.path("checkpoints") / args.name
    if out.exists():
        raise SystemExit(f"{out} exists: remove it or choose another --name")
    recipe, units, tensors = config.load_config(args.recipe), units_for_checkpoint(path), checkpoint.Tensors(path)
    plan = selected(recipe, units)
    model_config = check_model(path, recipe, plan, tensors)
    amax = {}
    if any(scheme == "nvfp4" for scheme, _ in plan):
        data = json.loads(Path(args.act_scales).read_text(encoding="utf-8"))
        amax = {site: float(v["amax"]) for site, v in data.items()}
        missing = {u["input_site"] for s, u in plan if s == "nvfp4"} - set(amax)
        if missing:
            raise SystemExit(f"no activation maximum for {sorted(missing)[:5]} in {args.act_scales}")
    partial = out.with_name(out.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)          # left by a build that did not finish
    partial.mkdir(parents=True)
    write(tensors, plan, amax, partial, args.device)
    quantization = checkpoint.quantization_config(units, {u["unit_id"]: s for s, u in plan})
    model_config["quantization_config"] = quantization
    (partial / "config.json").write_text(json.dumps(model_config, indent=2) + "\n", encoding="utf-8")
    (partial / "recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False), encoding="utf-8")
    checkpoint.copy_nonweight(path, partial)
    problems = check(partial, tensors, plan, amax, quantization)
    differences = compare(partial, args.compare) if args.compare else []
    for problem in (problems + differences)[:20]:
        print(f"   PROBLEM {problem}")
    config.write_record(partial, "build", recipe=recipe["name"], base=str(path), act_scales=args.act_scales,
                        torch=torch.__version__, problems=problems, differences=differences)
    if problems or differences:
        sys.exit(f"FAIL: the build stays in {partial}")
    partial.rename(out)
    print(f"PASS: {sum(s == 'nvfp4' for s, _ in plan)} NVFP4 and {sum(s != 'nvfp4' for s, _ in plan)} FP8 units -> {out}")


if __name__ == "__main__":
    main()
