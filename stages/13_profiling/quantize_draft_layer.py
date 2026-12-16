"""
Quantizes a checkpoint's MTP draft layer to FP8 (one scale per 128 x 128 block, dynamic activations).

  python stages/13_profiling/quantize_draft_layer.py --source my_model_quantized --name my_model_fp8_draft

Speculative decoding only outputs tokens the target model has verified, so the draft layer's precision changes how many
drafts are accepted (speed), not the outputs. Verify that: compare greedy outputs of both checkpoints in eager mode with
the same FlashInfer tactics (seed_tactics.py, then stages/10_single_request/latency.py and compare.py).

The target model's tensors stay bit-identical (checked); files without draft-layer weights are hard links to the source's
(copies if it is on another drive).
CPU only. Writes <checkpoints>/<name>/.
"""

import argparse
import json
import os
import shutil

import torch

from llmopt import checkpoint, config
from llmopt.fq import formats

PROJECTIONS = [*(f"self_attn.{p}_proj" for p in "qkvo"), *(f"mlp.{p}_proj" for p in ("gate", "up", "down"))]
DRAFT = ["mtp.fc", *(f"mtp.layers.0.{p}" for p in PROJECTIONS)]
TARGETS = [r"re:^mtp\.fc$", r"re:^mtp\.layers\.0\.self_attn\.(q|k|v|o)_proj$",
           r"re:^mtp\.layers\.0\.mlp\.(gate|up|down)_proj$"]
KEPT_IN_BF16 = "re:^mtp.*"               # the ignore entry that apply_recipe.py writes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="a checkpoint built by stages/09_build/apply_recipe.py")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    source, out = config.path("checkpoints") / args.source, config.path("checkpoints") / args.name
    if out.exists():
        raise SystemExit(f"{out} exists: remove it or choose another --name")
    final, out = out, out.with_name(out.name + ".partial")
    if out.exists():
        shutil.rmtree(out)              # left by a run that did not finish
    model_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    quantization = model_config["quantization_config"]
    if KEPT_IN_BF16 not in quantization["ignore"]:
        raise SystemExit(f"{source}: the draft layer is not in BF16")
    tensors, weights = checkpoint.Tensors(source), {f"{m}.weight" for m in DRAFT}
    missing = [n for n in weights if n not in tensors]
    if missing:
        raise SystemExit(f"{source} has no {missing[0]}")
    from safetensors.torch import save_file
    rewritten = {tensors.headers[n][0] for n in weights}
    out.mkdir(parents=True)
    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    for file in sorted(rewritten):
        shard = {}
        for name in (n for n in tensors if tensors.headers[n][0] == file):
            if name not in weights:
                shard[name] = tensors[name]
                continue
            w = tensors[name]
            q, scale = checkpoint.fp8_tensors(w, "fp8_block")
            shard[name], shard[name.replace(".weight", ".weight_scale")] = q, scale
            index["weight_map"][name.replace(".weight", ".weight_scale")] = file
            values = formats.fp8_block_qdq(w).float()
            print(f"   {name:40s} {tuple(w.shape)}  relative error {(values - w.float()).norm() / w.float().norm():.4f}")
        save_file(shard, str(out / file), metadata={"format": "pt"})
    for entry in source.iterdir():
        if entry.is_file() and entry.name not in rewritten | {"config.json", "model.safetensors.index.json",
                                                              "build.run.json"}:
            try:
                os.link(entry, out / entry.name)
            except OSError:
                shutil.copy2(entry, out / entry.name)
    index["metadata"]["total_size"] = sum((out / f).stat().st_size for f in set(index["weight_map"].values()))
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    # first in the list: the target model's patterns (".*layers.0...") would also match the draft layer's names
    quantization["config_groups"] = {"group_draft": checkpoint.config_group("fp8_block", TARGETS),
                                     **quantization["config_groups"]}
    quantization["ignore"] = [i for i in quantization["ignore"] if i != KEPT_IN_BF16]
    formats_used = {g["format"] for g in quantization["config_groups"].values()}
    quantization["format"] = "mixed-precision" if len(formats_used) > 1 else formats_used.pop()
    (out / "config.json").write_text(json.dumps(model_config, indent=2) + "\n", encoding="utf-8")
    built = checkpoint.Tensors(out)
    changed = [n for n in tensors if n not in weights and not checkpoint.same(tensors[n], built[n])]
    wrong = [n for n in weights if built[n].dtype != torch.float8_e4m3fn]
    if changed or wrong:
        raise SystemExit(f"FAIL: {changed + wrong}")
    config.write_record(out, "build", source=str(source), step="draft layer to FP8 block")
    out.rename(final)
    print(f"PASS: {len(weights)} draft-layer weights in FP8, {len(list(tensors)) - len(weights)} tensors unchanged -> {final}")


if __name__ == "__main__":
    main()
