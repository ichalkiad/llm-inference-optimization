"""
Quantization units: one unit per matrix multiplication the serving engine runs. Layers that vLLM fuses into one matrix
form one unit and must share one NVFP4 global scale. Pure Python: no torch at import time.

To support another architecture, change FUSED (from the model's `packed_modules_mapping` in vLLM), classify(),
input_site() and default_scheme(). Everything else in the pipeline works on the resulting list of units.
"""

# vLLM 0.29.0, model_executor/models/qwen3_5.py, packed_modules_mapping.
FUSED = {"qkv_proj": ["q_proj", "k_proj", "v_proj"], "gate_up_proj": ["gate_proj", "up_proj"],
         "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"], "in_proj_ba": ["in_proj_b", "in_proj_a"]}
MEMBER_OF = {member: fused for fused, members in FUSED.items() for member in members}
NOT_UNITS = ("embed_tokens", "norm", "conv1d", "patch_embed", "pos_embed")


def classify(module):
    """(block, layer, unit name) for a Linear module path; raises if a path does not resolve."""
    parts = module.split(".")
    if module == "lm_head":
        return "lm_head", None, "lm_head"
    if module.startswith("model.language_model.layers."):
        layer, kind, name = int(parts[3]), parts[4], parts[5]
        block = {"self_attn": "full_attention", "linear_attn": "gdn", "mlp": "mlp"}.get(kind)
        if block and len(parts) == 6:
            return block, layer, MEMBER_OF.get(name, name)
    elif module == "mtp.fc":
        return "mtp", None, "fc"
    elif module.startswith("mtp.layers.") and len(parts) == 5:
        return "mtp", int(parts[2]), f"{parts[3]}.{MEMBER_OF.get(parts[4], parts[4])}"
    elif module.startswith("model.visual.blocks.") and len(parts) == 6:
        return "vision", int(parts[3]), f"{parts[4]}.{parts[5]}"
    elif module.startswith("model.visual.merger.") and len(parts) == 4:
        return "vision", None, f"merger.{parts[3]}"
    raise ValueError(f"Linear weight does not resolve to a unit: {module}")


def unit_id(block, layer, name):
    if block == "lm_head":
        return "lm_head"
    if block == "mtp":
        return f"mtp.{name}" if layer is None else f"mtp.L{layer}.{name}"
    if block == "vision":
        return f"vision.{name}" if layer is None else f"vision.B{layer:02d}.{name}"
    short = {"full_attention": "attn", "gdn": "gdn", "mlp": "mlp"}[block]
    return f"L{layer:02d}.{short}.{name}"


def input_site(block, layer, name):
    """Units reading the same input tensor share a site (one static activation scale per site)."""
    leaf = name.split(".")[-1]
    if block == "lm_head":
        return "final_norm_out"
    if block in ("full_attention", "gdn", "mlp"):
        where = {"qkv_proj": "attn_in", "o_proj": "attn_out", "in_proj_qkvz": "gdn_in", "in_proj_ba": "gdn_in",
                 "out_proj": "gdn_out", "gate_up_proj": "mlp_in", "down_proj": "mlp_down_in"}[leaf]
        return f"L{layer:02d}.{where}"
    if block == "mtp":
        if name == "fc":
            return "mtp.fc_in"
        where = {"qkv_proj": "attn_in", "o_proj": "attn_out", "gate_up_proj": "mlp_in", "down_proj": "mlp_down_in"}[leaf]
        return f"mtp.L{layer}.{where}"
    if layer is None:
        return {"linear_fc1": "vision.merger_in", "linear_fc2": "vision.merger_mid"}[leaf]
    where = {"qkv": "attn_in", "proj": "attn_out", "linear_fc1": "mlp_in", "linear_fc2": "mlp_down_in"}[leaf]
    return f"vision.B{layer:02d}.{where}"


def default_scheme(block, name):
    """The scheme a unit gets in an all-NVFP4 recipe; units that stay BF16 carry the reason."""
    if block == "vision":
        return "bf16 (always)"
    if block == "mtp":
        return "bf16 (the draft layer: stages/13_profiling)"
    if block == "lm_head":
        return "bf16 (revisited in stages/08_allocation)"
    if name.endswith("in_proj_ba"):
        return "bf16 (slower in NVFP4: stages/04_diagnosis)"
    return "nvfp4"


def is_not_unit(module):
    leaf = module.split(".")[-1]
    return any(token in leaf for token in NOT_UNITS) or "embed_tokens" in module


def derive_units(linear_shapes, layer_types):
    """
    Units from {module path: (N, K)} of the Linear weights and the text config's layer_types. Fused members are
    ordered as vLLM concatenates them; raises if a fused group is incomplete or its members differ in K.
    """
    units = {}
    for module, (n, k) in sorted(linear_shapes.items()):
        if is_not_unit(module):
            continue
        block, layer, name = classify(module)
        uid = unit_id(block, layer, name)
        layer_type = (layer_types[layer] if block in ("full_attention", "gdn", "mlp")
                      else {"lm_head": "model", "mtp": "mtp", "vision": "vision"}[block])
        if (block == "full_attention" and layer_type != "full_attention") or \
                (block == "gdn" and layer_type != "linear_attention"):
            raise ValueError(f"{module}: block {block} in a {layer_type} layer")
        entry = units.setdefault(uid, {"unit_id": uid, "block": block, "layer_idx": layer, "layer_type": layer_type,
                                       "members": [], "member_shapes": [], "input_site": input_site(block, layer, name),
                                       "default_scheme": default_scheme(block, name)})
        entry["members"].append(module)
        entry["member_shapes"].append([int(n), int(k)])
    for entry in units.values():
        leaf = entry["unit_id"].split(".")[-1]
        if leaf in FUSED:
            order = [m.split(".")[-1] for m in entry["members"]]
            if sorted(order) != sorted(FUSED[leaf]):
                raise ValueError(f"{entry['unit_id']}: members {order} do not match vLLM's fusion {FUSED[leaf]}")
            pairs = sorted(zip(entry["members"], entry["member_shapes"]),
                           key=lambda x: FUSED[leaf].index(x[0].split(".")[-1]))
            entry["members"], entry["member_shapes"] = [p[0] for p in pairs], [p[1] for p in pairs]
        if len({k for _, k in entry["member_shapes"]}) != 1:
            raise ValueError(f"{entry['unit_id']}: fused members differ in input size")
        entry["N"] = sum(n for n, _ in entry["member_shapes"])
        entry["K"] = entry["member_shapes"][0][1]
        entry["params"] = entry["N"] * entry["K"]
    return list(units.values())


def units_for_model(model):
    """Units of a loaded HF model (its Linear modules); the MTP head is not part of an HF model."""
    import torch
    shapes = {name: tuple(m.weight.shape) for name, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    return derive_units(shapes, list(model.config.text_config.layer_types))


def units_for_checkpoint(path):
    """Units of a checkpoint folder, from its safetensors headers and config.json: no weights are loaded."""
    import json
    import struct
    from pathlib import Path
    path, shapes = Path(path), {}
    for file in sorted(path.glob("*.safetensors")):
        with open(file, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        shapes.update({name[:-len(".weight")]: tuple(entry["shape"]) for name, entry in header.items()
                       if name.endswith(".weight") and len(entry["shape"]) == 2})
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    return derive_units(shapes, config["text_config"]["layer_types"])


def base_units():
    """
    Units of the model in configs/model.yaml. The list for the tutorial's model is in reference/units.json, so that the
    cost model and the allocation run without its weights; any other model's is read from its checkpoint.
    """
    import json
    import os
    from llmopt import config
    file, spec = config.home() / "reference" / "units.json", config.load_config("model.yaml")
    if file.is_file() and not os.environ.get("LLMOPT_MODEL"):
        shipped = json.loads(file.read_text(encoding="utf-8"))
        if shipped["model"] == {"id": spec["id"], "revision": spec.get("revision")}:
            return shipped["units"]
    return units_for_checkpoint(config.model_path())
