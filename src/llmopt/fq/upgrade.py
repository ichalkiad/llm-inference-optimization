"""
A fixed quantized baseline in the BF16 Hugging Face model with one unit at a time switched to another scheme, and a
layer-boundary cache that lets each switched pass start at a cached layer input.

Baseline. The baseline's weights go into the BF16 model:
- from a compressed-tensors checkpoint: its exact dequantized weights and its stored input global scales (one per fused
  unit, the members' maximum, as vLLM uses);
- without one: NVFP4 fake quantization of the BF16 weights with static activation scales, i.e. round-to-nearest.
Each quantized unit then gets the activation pre-hook of its scheme. No copy of the BF16 weights stays in host memory:
a switched unit's BF16 weights are read again from the base checkpoint.

Switching. switch(unit_id, scheme) gives one unit new weights, quantized from its original BF16 weights, and the
activation hook of that scheme; revert() puts back the baseline's weights (the same tensors) and hook.

Boundary cache. capture() runs one full forward and keeps, on the CPU, the hidden states entering the chosen decoder
layers and the keyword arguments the language model received. resume() runs the language model from one of those layer
inputs with the layers below it skipped; with nothing below the boundary changed, the final hidden states equal a full
forward's (tests/test_upgrade.py).
"""

from pathlib import Path

import torch

from llmopt.fq import formats
from llmopt.fq.apply import _activation_hook, _by_rows, _candidates, _headers, _modules, dequantize_fp8, dequantize_nvfp4

DECODER_BLOCKS = ("full_attention", "gdn", "mlp")
SCHEMES = ("bf16", "nvfp4", "fp8_channel", "fp8_block")


def _qdq(scheme, w, gs=None):
    if scheme == "nvfp4":
        return _by_rows(formats.nvfp4_qdq, w, gs.to(w.device))
    if scheme == "fp8_channel":
        return _by_rows(formats.fp8_channel_qdq, w)
    if scheme == "fp8_block":
        return _by_rows(formats.fp8_block_qdq, w)
    return w


def act_global_scale(amax):
    """An NVFP4 input global scale from a static amax, as fq.apply computes it from the calibrated scales."""
    return formats.nvfp4_global_scale(torch.tensor(float(amax), dtype=torch.bfloat16))


class Baseline:
    """The baseline in the model, one unit switchable at a time. units: fq.units.units_for_model(model)."""

    def __init__(self, model, units, base_path, checkpoint=None, act_scales=None, unit_ids=None):
        self.model, self.base_path = model, Path(base_path)
        self.units = {u["unit_id"]: u for u in units}
        self.act_scales = act_scales or {}
        self.scheme, self.act_gs, self.hooks = {}, {}, {}
        self._files, self._saved = {}, None
        self._base_names = _headers(self.base_path)
        candidates = unit_ids or [u["unit_id"] for u in units
                                  if u["block"] in DECODER_BLOCKS + ("lm_head",)]
        with torch.no_grad():
            if checkpoint:
                self._from_checkpoint(Path(checkpoint), candidates)
            else:
                self._round_to_nearest([uid for uid in candidates if self.units[uid]["default_scheme"] == "nvfp4"])
        for uid in self.scheme:
            self._hook(uid, self.scheme[uid], self.act_gs.get(uid))

    # --- reading tensors --------------------------------------------------------------------------------------------

    def _tensor(self, path, names, name):
        from safetensors import safe_open
        key = (str(path), names[name])
        if key not in self._files:
            self._files[key] = safe_open(str(Path(path) / names[name]), framework="pt")
        return self._files[key].get_tensor(name)

    def base_weight(self, name):
        """A Linear's BF16 weight as stored in the base checkpoint."""
        prefix = next((p for p in _candidates(name) if f"{p}.weight" in self._base_names), None)
        if prefix is None:
            raise KeyError(f"{name}.weight is not in {self.base_path}")
        return self._tensor(self.base_path, self._base_names, f"{prefix}.weight")

    # --- the baseline -----------------------------------------------------------------------------------------------

    def _from_checkpoint(self, path, candidates):
        names = _headers(path)
        for uid in candidates:
            unit, schemes, input_gs = self.units[uid], set(), []
            for name, module in _modules(self.model, unit):
                prefix = next((p for p in _candidates(name)
                               if f"{p}.weight_packed" in names or f"{p}.weight" in names), None)
                if prefix is None:
                    raise KeyError(f"{name}: not in {path}")
                n, k = module.weight.shape
                if f"{prefix}.weight_packed" in names:
                    w = dequantize_nvfp4(self._tensor(path, names, f"{prefix}.weight_packed"),
                                         self._tensor(path, names, f"{prefix}.weight_scale"),
                                         self._tensor(path, names, f"{prefix}.weight_global_scale"), n, k)
                    schemes.add("nvfp4")
                    if f"{prefix}.input_global_scale" in names:
                        input_gs.append(float(self._tensor(path, names, f"{prefix}.input_global_scale")))
                else:
                    raw = self._tensor(path, names, f"{prefix}.weight")
                    if raw.dtype != torch.float8_e4m3fn:
                        schemes.add("bf16")            # stored unquantized: the base model's own weights
                        continue
                    scale = self._tensor(path, names, f"{prefix}.weight_scale")
                    w = dequantize_fp8(raw, scale)
                    schemes.add("fp8_block" if scale.shape[-1] > 1 else "fp8_channel")
                module.weight.data = w.to(module.weight.device, module.weight.dtype)
            if len(schemes) != 1:
                raise ValueError(f"{uid}: members in different formats {schemes}")
            scheme = schemes.pop()
            if scheme == "bf16":
                continue
            self.scheme[uid] = scheme
            if scheme == "nvfp4":
                if not input_gs:
                    raise KeyError(f"{uid}: no input_global_scale in {path}")
                self.act_gs[uid] = torch.tensor([max(input_gs)], dtype=torch.float32)

    def _round_to_nearest(self, uids):
        for uid in uids:
            unit = self.units[uid]
            members = _modules(self.model, unit)
            gs = formats.nvfp4_weight_global_scale([m.weight.data for _, m in members])
            for _, module in members:
                module.weight.data = _qdq("nvfp4", module.weight.data, gs)
            if unit["input_site"] not in self.act_scales:
                raise KeyError(f"{uid}: no static activation scale for {unit['input_site']}")
            self.scheme[uid] = "nvfp4"
            self.act_gs[uid] = act_global_scale(self.act_scales[unit["input_site"]])

    def _hook(self, uid, scheme, gs):
        if scheme == "bf16":
            return
        members = _modules(self.model, self.units[uid])
        cache = {"readers": len(members)}    # the members read one input: quantize it once per forward
        self.hooks[uid] = [m.register_forward_pre_hook(_activation_hook(scheme, gs, cache)) for _, m in members]

    def _unhook(self, uid):
        for handle in self.hooks.pop(uid, []):
            handle.remove()

    # --- switching one unit -----------------------------------------------------------------------------------------

    def switch(self, uid, scheme=None):
        """Unit uid in another scheme, from its BF16 weights; every other unit stays as in the baseline. uid may also be a list
        of unit ids (an upgrade set), switched together and reverted together, or a {unit id: scheme} mapping
        (a set in mixed schemes, e.g. an allocation with lm_head in NVFP4; scheme is then not given)."""
        if self._saved is not None:
            raise RuntimeError(f"{self._saved['uids']} still switched: revert() first")
        if isinstance(uid, dict):
            if scheme is not None:
                raise ValueError("a {unit: scheme} mapping carries its schemes: no scheme argument")
            pairs = list(uid.items())
        else:
            pairs = [(one, scheme) for one in ([uid] if isinstance(uid, str) else list(uid))]
        for _, one_scheme in pairs:
            if one_scheme not in SCHEMES:
                raise ValueError(f"unknown scheme {one_scheme}")
        self._saved = {"uids": [one for one, _ in pairs], "weights": {}}
        for one, scheme in pairs:
            unit = self.units[one]
            members = _modules(self.model, unit)
            self._saved["weights"].update({name: m.weight.data for name, m in members})
            self._unhook(one)
            with torch.no_grad():
                bf16 = {name: self.base_weight(name).to(m.weight.device, m.weight.dtype) for name, m in members}
                gs = formats.nvfp4_weight_global_scale(list(bf16.values())) if scheme == "nvfp4" else None
                for name, module in members:
                    module.weight.data = _qdq(scheme, bf16[name], gs)
            act = None
            if scheme == "nvfp4":
                if unit["input_site"] not in self.act_scales:
                    raise KeyError(f"{one}: no static activation scale for {unit['input_site']}")
                act = act_global_scale(self.act_scales[unit["input_site"]])
            self._hook(one, scheme, act)

    def revert(self):
        """Back to the baseline: the switched units' own weight tensors and activation hooks."""
        saved, self._saved = self._saved, None
        if saved is None:
            return
        for uid in saved["uids"]:
            self._unhook(uid)
        for name, weight in saved["weights"].items():
            self.model.get_submodule(name).weight.data = weight
        for uid in saved["uids"]:
            if uid in self.scheme:
                self._hook(uid, self.scheme[uid], self.act_gs.get(uid))

    def close(self):
        self.revert()
        for uid in list(self.hooks):
            self._unhook(uid)


# --- layer-boundary cache -------------------------------------------------------------------------------------------

def _to(value, device):
    return value.to(device) if torch.is_tensor(value) else value


def capture(model, batch, boundaries):
    """One full forward of the composite model. Returns its final hidden states [T, H] and the cache entry: the hidden
    states entering each boundary layer ([T, H], CPU) and the language model's keyword arguments (CPU)."""
    lm = model.model.language_model
    hidden, kwargs_in, handles = {}, {}, []

    def lm_hook(module, args, kwargs):
        kwargs_in.update({k: _to(v, "cpu") for k, v in kwargs.items() if k != "inputs_embeds"})

    def layer_hook(b):
        def hook(module, args, kwargs):
            hidden[b] = (args[0] if args else kwargs["hidden_states"])[0].to("cpu", copy=True)
        return hook

    handles.append(lm.register_forward_pre_hook(lm_hook, with_kwargs=True))
    handles += [lm.layers[b].register_forward_pre_hook(layer_hook(b), with_kwargs=True) for b in boundaries]
    try:
        with torch.no_grad():
            out = model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[0]
    finally:
        for handle in handles:
            handle.remove()
    return out, {"hidden": hidden, "kwargs": kwargs_in}


def _skip(hidden_states, *args, **kwargs):
    return hidden_states


def resume(model, entry, boundary):
    """Final hidden states [T, H] of the language model from the hidden states entering layer `boundary` (a cache
    entry from capture()), with layers 0 .. boundary - 1 skipped."""
    lm = model.model.language_model
    device = lm.norm.weight.device
    skipped = list(lm.layers[:boundary])
    for layer in skipped:
        layer.forward = _skip
    try:
        kwargs = {k: _to(v, device) for k, v in entry["kwargs"].items()}
        kwargs["inputs_embeds"] = entry["hidden"][boundary].to(device).unsqueeze(0)
        with torch.no_grad():
            return lm(**kwargs).last_hidden_state[0]
    finally:
        for layer in skipped:
            del layer.forward


def boundary_for(layer, boundaries):
    """The nearest cached boundary at or below a layer."""
    below = [b for b in boundaries if b <= layer]
    if not below:
        raise ValueError(f"no cached boundary at or below layer {layer} (boundaries {sorted(boundaries)})")
    return max(below)
