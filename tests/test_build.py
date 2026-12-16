"""The recipe builder and the draft-layer step on a small checkpoint, through their command lines."""

import json
import os
import subprocess
import sys

import pytest
import yaml

torch = pytest.importorskip("torch")

from conftest import REPOSITORY  # noqa: E402
from llmopt.checkpoint import Tensors  # noqa: E402
from llmopt.fq.units import units_for_checkpoint  # noqa: E402


def run(script, *arguments, **environment):
    return subprocess.run([sys.executable, str(REPOSITORY / "stages" / script), *map(str, arguments)], text=True,
                          capture_output=True, env={**os.environ, **{k: str(v) for k, v in environment.items()}})


@pytest.fixture
def checkpoint(make_tiny, tmp_path):
    """A BF16 checkpoint of the small model with a draft layer, a recipe and activation maxima."""
    from safetensors.torch import load_file, save_file
    model = make_tiny()
    folder = tmp_path / "bf16"
    model.save_pretrained(folder)
    names = ["mtp.fc", *(f"mtp.layers.0.self_attn.{p}_proj" for p in "qkvo"),
             *(f"mtp.layers.0.mlp.{p}_proj" for p in ("gate", "up", "down"))]
    file = folder / "model.safetensors"
    tensors = load_file(str(file))
    tensors.update({f"{n}.weight": torch.randn(256, 256, dtype=torch.bfloat16) for n in names})
    save_file(tensors, str(file), metadata={"format": "pt"})
    units = [u for u in units_for_checkpoint(folder) if u["block"] not in ("vision", "mtp")]
    schemes = {u["unit_id"]: u["default_scheme"] if u["default_scheme"] == "nvfp4" else "bf16" for u in units}
    schemes.update({"L00.mlp.down_proj": "fp8_block", "L03.attn.qkv_proj": "fp8_channel", "lm_head": "nvfp4"})
    recipe = {"name": "test", "architecture": "Qwen3_5ForConditionalGeneration", "units": schemes}
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(recipe))
    (tmp_path / "scales.json").write_text(json.dumps({u["input_site"]: {"amax": 4.0} for u in units}))
    return tmp_path


def test_build_then_quantize_the_draft_layer(checkpoint):
    environment = {"LLMOPT_MODEL": checkpoint / "bf16", "LLMOPT_CHECKPOINTS": checkpoint,
                   "LLMOPT_RESULTS": checkpoint / "results"}
    arguments = ("--recipe", checkpoint / "recipe.yaml", "--act-scales", checkpoint / "scales.json")
    built = run("09_build/apply_recipe.py", *arguments, "--name", "built", **environment)
    assert built.returncode == 0, built.stdout + built.stderr
    again = run("09_build/apply_recipe.py", *arguments, "--name", "again", "--compare", checkpoint / "built",
                **environment)
    assert again.returncode == 0 and " 0 differences" in again.stdout, again.stdout + again.stderr
    quantization = json.loads((checkpoint / "built" / "config.json").read_text())["quantization_config"]
    assert quantization["format"] == "mixed-precision" and "re:^mtp.*" in quantization["ignore"]

    draft = run("13_profiling/quantize_draft_layer.py", "--source", "built", "--name", "draft", **environment)
    assert draft.returncode == 0, draft.stdout + draft.stderr
    before, after = Tensors(checkpoint / "built"), Tensors(checkpoint / "draft")
    assert after["mtp.fc.weight"].dtype == torch.float8_e4m3fn and before["mtp.fc.weight"].dtype == torch.bfloat16
    assert set(after) - set(before) == {n.replace(".weight", ".weight_scale") for n in before if n.startswith("mtp.")}
