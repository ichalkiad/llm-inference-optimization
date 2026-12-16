"""
Reading and writing compressed-tensors checkpoints on the CPU: tensor headers, lazy access, the FP8 and NVFP4 tensors
as llm-compressor stores them, config groups, and shard writing.
"""

import functools
import hashlib
import json
import re
import shutil
import struct
from pathlib import Path

import torch

from llmopt.fq import formats, four_six

NVFP4_KEYS = ("weight_packed", "weight_scale", "weight_global_scale", "input_global_scale")
NONWEIGHT = ["chat_template.jinja", "generation_config.json", "merges.txt", "preprocessor_config.json",
             "tokenizer.json", "tokenizer_config.json", "video_preprocessor_config.json", "vocab.json"]
SHARD_BYTES = 5 * 2**30
FORMAT_OF = {"nvfp4": "nvfp4-pack-quantized", "fp8_block": "float-quantized", "fp8_channel": "float-quantized"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def headers(path):
    """{tensor: (file, header entry)} over a checkpoint's shards; no tensor is read."""
    out = {}
    for file in sorted(Path(path).glob("*.safetensors")):
        with open(file, "rb") as handle:
            header = json.loads(handle.read(struct.unpack("<Q", handle.read(8))[0]))
        out.update({name: (file.name, entry) for name, entry in header.items() if name != "__metadata__"})
    if not out:
        raise SystemExit(f"{path}: no safetensors files")
    return out


class Tensors:
    """Lazy access to a checkpoint's tensors by name."""

    def __init__(self, path):
        self.path, self.headers, self._handles = Path(path), headers(path), {}

    def __contains__(self, name):
        return name in self.headers

    def __iter__(self):
        return iter(self.headers)

    def __len__(self):
        return len(self.headers)

    def __getitem__(self, name):
        from safetensors import safe_open
        file = self.headers[name][0]
        if file not in self._handles:
            self._handles[file] = safe_open(str(self.path / file), framework="pt")
        return self._handles[file].get_tensor(name)


def as_bytes(tensor):
    """A tensor's raw bytes, so that comparisons are exact for every dtype."""
    return tensor.contiguous().view(torch.uint8).flatten() if tensor.numel() else tensor


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(as_bytes(a), as_bytes(b))


def copy_nonweight(source, target):
    """Tokenizer, chat template, processor and generation config."""
    for name in NONWEIGHT:
        if (Path(source) / name).exists():
            shutil.copy2(Path(source) / name, Path(target) / name)


# --- quantized tensors ----------------------------------------------------------------------------------------------

def fp8_tensors(w, variant):
    """(FP8 E4M3 weight, BF16 weight_scale) as llm-compressor stores them; q * scale = the fake-quantized weight."""
    if variant == "fp8_channel":
        scale = formats._fp8_scale(w.abs().amax(dim=-1, keepdim=True))
        return formats.round_fp8(w / scale).to(torch.float8_e4m3fn), scale
    block = formats.FP8_BLOCK
    n, k = w.shape
    padded = torch.nn.functional.pad(w, (0, (-k) % block, 0, (-n) % block))
    tiles = padded.unflatten(0, (padded.shape[0] // block, block)).unflatten(-1, (padded.shape[1] // block, block))
    scale = formats._fp8_scale(tiles.abs().amax(dim=(1, 3), keepdim=True))
    q = formats.round_fp8(tiles / scale).flatten(2, 3).flatten(0, 1)[:n, :k].contiguous()
    return q.to(torch.float8_e4m3fn), scale[:, 0, :, 0].contiguous()


def input_global_scale(amax):
    """The static NVFP4 activation scale from the largest |x| seen in calibration."""
    return formats.nvfp4_global_scale(torch.tensor(float(amax), dtype=torch.bfloat16))


def unit_tensors(scheme, weights, amax=None):
    """
    The stored tensors of one unit: a list with one {suffix: tensor} per member. NVFP4 uses Four Over Six block scales
    and one weight and one input global scale for all members.
    """
    if scheme != "nvfp4":
        return [dict(zip(("weight", "weight_scale"), fp8_tensors(w, scheme))) for w in weights]
    gs, igs, out = four_six.group_global_scale(weights), input_global_scale(amax), []
    for w in weights:
        q, scale, _ = four_six.quantize(w, gs)
        out.append({"weight_packed": four_six.pack(q), "weight_scale": scale.to(formats.FP8),
                    "weight_global_scale": gs.reshape(1).clone(),       # own storage per member (safetensors)
                    "input_global_scale": igs.reshape(1).clone()})
    return out


# --- quantization_config --------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _schemes():
    return json.loads((Path(__file__).parent / "compressed_tensors_groups.json").read_text(encoding="utf-8"))


def config_group(scheme, targets):
    """A compressed-tensors config group for a scheme, as llm-compressor serializes it."""
    return dict(sorted({**_schemes()[scheme], "targets": targets}.items()))


def layer_regexes(modules):
    """Config-group targets that cover exactly these modules: one regular expression per decoder layer."""
    by_layer, others = {}, []
    for module in modules:
        m = re.search(r"layers\.(\d+)\.(.+)$", module)
        if m:
            by_layer.setdefault(int(m.group(1)), set()).add(m.group(2))
        else:                                    # outside the decoder layers: lm_head
            others.append(r"re:.*" + re.escape(module) + "$")
    return [r"re:.*layers\." + str(layer) + r"\.(" + "|".join(re.escape(name) for name in sorted(names)) + ")$"
            for layer, names in sorted(by_layer.items())] + sorted(others)


def quantization_config(units, schemes):
    """The quantization_config vLLM reads, for {unit id: scheme}: one group per scheme that is used, and every other
    Linear in the ignore list (the MTP draft layer as one pattern)."""
    members_by_scheme, ignore = {s: [] for s in ("fp8_block", "fp8_channel", "nvfp4")}, []
    for unit in units:
        scheme = schemes.get(unit["unit_id"], "bf16")
        if scheme != "bf16":
            members_by_scheme[scheme] += unit["members"]
        elif unit["block"] != "mtp":
            ignore += unit["members"]
    ignore.append("re:^mtp.*")
    groups = [config_group(scheme, layer_regexes(sorted(members)))
              for scheme, members in members_by_scheme.items() if members]
    return {"config_groups": {f"group_{i}": g for i, g in enumerate(groups)},
            "format": "mixed-precision" if len(groups) > 1 else groups[0]["format"],
            "global_compression_ratio": None, "ignore": ignore, "kv_cache_scheme": None,
            "quant_method": "compressed-tensors", "quantization_status": "compressed", "sparsity_config": {},
            "transform_config": {}, "version": "0.19.0"}


def matches(targets, name):
    return any(re.match(t[3:], name) if t.startswith("re:") else name == t for t in targets)


def check_nvfp4(path, base_path, units, schemes, amax=None, device="cpu"):
    """
    Checks an all-NVFP4 checkpoint (stages/05_nvfp4_recipes/build.py) against the BF16 model it was made from. Returns
    {check: bool}: exactly the recipe's modules are quantized; every other tensor is bit-identical; the members of a
    fused unit share one weight and one input global scale; the weights equal fake quantization's, bit for bit; and the
    activation scales equal those from amax. The last two hold for round-to-nearest only.
    """
    from llmopt.fq.apply import dequantize_nvfp4
    built, base = Tensors(path), Tensors(base_path)
    quantized = [u for u in units if schemes.get(u["unit_id"]) == "nvfp4"]
    members = {m for u in quantized for m in u["members"]}
    result = {"quantized_modules": members == {n[:-len(".weight_packed")] for n in built if n.endswith(".weight_packed")},
              "rest_bit_identical": all(n in built and same(base[n], built[n]) for n in base
                                        if n.removesuffix(".weight") not in members)}
    if not result["quantized_modules"]:
        return result
    shared = weights = scales = True
    for unit in quantized:
        gs = {float(built[f"{m}.weight_global_scale"]) for m in unit["members"]}
        igs = {float(built[f"{m}.input_global_scale"]) for m in unit["members"]}
        shared &= len(gs) == 1 and len(igs) == 1
        if amax:
            scales &= igs == {float(input_global_scale(amax[unit["input_site"]]))}
        for member, (n, k) in zip(unit["members"], unit["member_shapes"]):
            gs_tensor = built[f"{member}.weight_global_scale"].float().reshape(1)
            stored = dequantize_nvfp4(built[f"{member}.weight_packed"], built[f"{member}.weight_scale"], gs_tensor, n, k)
            expected = formats.nvfp4_qdq(base[f"{member}.weight"].to(device), gs_tensor.to(device)).cpu()
            weights &= torch.equal(stored, expected)
    return {**result, "fused_scales_shared": shared, "weights_equal_fake_quantization": weights,
            "activation_scales_equal_calibration": scales}


# --- writing --------------------------------------------------------------------------------------------------------

class ShardWriter:
    """Writes tensors in arrival order into shards of about SHARD_BYTES, then the index."""

    def __init__(self, out):
        self.out, self.buffer, self.size, self.parts, self.where = Path(out), {}, 0, [], {}

    def add(self, name, tensor):
        if name in self.where or name in self.buffer:
            raise ValueError(f"{name} written twice")
        self.buffer[name] = tensor.contiguous()
        self.size += tensor.numel() * tensor.element_size()
        if self.size >= SHARD_BYTES:
            self._flush()

    def _flush(self):
        from safetensors.torch import save_file
        if not self.buffer:
            return
        part = f"part-{len(self.parts) + 1:05d}.safetensors"
        save_file(self.buffer, str(self.out / part), metadata={"format": "pt"})
        self.parts.append(part)
        self.where.update({name: part for name in self.buffer})
        self.buffer, self.size = {}, 0

    def finish(self):
        self._flush()
        final = {p: f"model-{i:05d}-of-{len(self.parts):05d}.safetensors" for i, p in enumerate(self.parts, 1)}
        for part, name in final.items():
            (self.out / part).rename(self.out / name)
        total = sum((self.out / name).stat().st_size for name in final.values())
        weight_map = {name: final[part] for name, part in sorted(self.where.items())}
        (self.out / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2) + "\n", encoding="utf-8")
        return len(final)
