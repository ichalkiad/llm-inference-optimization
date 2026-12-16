"""Fake quantization, unit switching and the layer cache on a small random model with the real architecture."""

import pytest

torch = pytest.importorskip("torch")

from llmopt.fq import apply, formats, upgrade  # noqa: E402
from llmopt.fq.units import FUSED, units_for_model  # noqa: E402


def forward(model, inputs):
    with torch.no_grad():
        return model(**inputs).logits


def final_hidden(model, inputs):
    with torch.no_grad():
        return model.model(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]


@pytest.fixture
def setting(make_tiny):
    """(model, units, {unit: nvfp4}, activation maxima, inputs)"""
    model = make_tiny()
    units = units_for_model(model)
    torch.manual_seed(1)
    inputs = {"input_ids": torch.randint(0, 200000, (1, 48)), "attention_mask": torch.ones(1, 48, dtype=torch.long)}
    amax, hooks = {}, []
    for unit in units:
        def hook(_, args, site=unit["input_site"]):
            amax[site] = max(amax.get(site, 0.0), float(args[0].abs().max()))
        hooks.append(model.get_submodule(unit["members"][0]).register_forward_pre_hook(hook))
    forward(model, inputs)
    for hook in hooks:
        hook.remove()
    recipe = {u["unit_id"]: "nvfp4" for u in units if u["block"] in upgrade.DECODER_BLOCKS
              and u["default_scheme"] == "nvfp4"}
    return model, units, recipe, amax, inputs


def test_apply_and_restore(setting):
    model, units, recipe, amax, inputs = setting
    before, weights = forward(model, inputs), {k: v.clone() for k, v in model.state_dict().items()}
    state = apply.apply(model, recipe, act_scales=amax, units=units)
    changed = forward(model, inputs)
    assert torch.isfinite(changed).all() and not torch.equal(changed, before)
    for unit in (u for u in units if u["unit_id"] in recipe):
        assert unit["unit_id"].split(".")[-1] not in FUSED or len(unit["members"]) > 1
        originals = [weights[f"{m}.weight"] for m in unit["members"]]
        shared = formats.nvfp4_weight_global_scale(originals)         # one scale for all members of a fused unit
        assert state["global_scales"][unit["unit_id"]] == float(shared)
        for member, w in zip(unit["members"], originals):
            assert torch.equal(model.get_submodule(member).weight.data, formats.nvfp4_qdq(w, shared))
    apply.restore(model)
    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    assert torch.equal(forward(model, inputs), before)


def test_switching_a_unit_equals_applying_the_mixed_recipe(setting, make_tiny, tmp_path):
    from safetensors.torch import save_file
    model, units, recipe, amax, inputs = setting
    save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, str(tmp_path / "model.safetensors"))
    reference, baseline = make_tiny(), upgrade.Baseline(model, units, tmp_path, act_scales=amax)
    apply.apply(reference, recipe, act_scales=amax, units=units)
    start = forward(model, inputs)
    assert torch.equal(start, forward(reference, inputs))
    for change in ({"L00.gdn.in_proj_qkvz": "fp8_channel"}, {"L03.attn.qkv_proj": "fp8_block"},
                   {"L00.mlp.down_proj": "fp8_block", "L02.gdn.out_proj": "fp8_channel", "lm_head": "nvfp4"}):
        baseline.switch(change)
        apply.apply(reference, {**recipe, **change}, act_scales=amax, units=units)
        assert torch.equal(forward(model, inputs), forward(reference, inputs)), change
        baseline.revert()
    assert torch.equal(forward(model, inputs), start)
    baseline.switch("L00.mlp.down_proj", "fp8_block")
    with pytest.raises(RuntimeError):                                # one change at a time
        baseline.switch("L01.mlp.down_proj", "fp8_block")


def test_resuming_from_a_cached_layer(setting, tmp_path):
    from safetensors.torch import save_file
    model, units, _, amax, inputs = setting
    save_file({k: v.contiguous().clone() for k, v in model.state_dict().items()}, str(tmp_path / "model.safetensors"))
    baseline = upgrade.Baseline(model, units, tmp_path, act_scales=amax)
    full = final_hidden(model, inputs)
    captured, entry = upgrade.capture(model, inputs, [0, 2])
    assert torch.equal(captured, full)
    assert all(torch.equal(upgrade.resume(model, entry, b), full) for b in (0, 2))
    baseline.switch("L02.mlp.down_proj", "fp8_block")                # at the cached layer: seen
    assert torch.equal(upgrade.resume(model, entry, 2), final_hidden(model, inputs))
    baseline.revert()
    baseline.switch("L01.mlp.down_proj", "fp8_block")                # below it: missed, so layer 1 resumes from 0
    assert not torch.equal(upgrade.resume(model, entry, 2), final_hidden(model, inputs))
    assert upgrade.boundary_for(1, [0, 2]) == 0
