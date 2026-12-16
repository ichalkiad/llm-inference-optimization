"""
Tests run on a CPU without the model's weights. Those on the small random model need its config.json (from the Hugging
Face cache, or downloaded: a few MB) and are skipped without it.
"""

import importlib.util
import os
import sys
from pathlib import Path

# transformers would pick the CUDA kernels of fla and causal-conv1d if they are installed, whatever the device
os.environ["USE_HUB_KERNELS"] = "0"
sys.modules["fla"] = sys.modules["causal_conv1d"] = None

import pytest  # noqa: E402

REPOSITORY = Path(__file__).resolve().parents[1]
os.environ.setdefault("LLMOPT_HOME", str(REPOSITORY))


def load_stage(path):
    """A stage script as a module (folder names that start with a digit cannot be imported by name)."""
    file = REPOSITORY / "stages" / path
    spec = importlib.util.spec_from_file_location(file.stem, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stage():
    return load_stage


@pytest.fixture
def make_tiny():
    """A function that returns a new small random model, the same one every time."""
    pytest.importorskip("transformers")
    from llmopt.model import tiny_model
    try:
        tiny_model()
    except Exception as error:
        pytest.skip(f"no small model: {error!r}"[:300])
    return tiny_model
