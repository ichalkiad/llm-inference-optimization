"""
Paths, configuration files and run records.

The workspace is the repository folder: the folder LLMOPT_HOME names, else the nearest parent of the current folder that
holds configs/paths.yaml, else the checkout this package was installed from (pip install -e). Every path in
configs/paths.yaml is relative to it, and each can be overridden by an environment variable (LLMOPT_<KEY>).
"""

import datetime
import functools
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

import yaml

PACKAGES = ("torch", "transformers", "vllm", "compressed-tensors", "llmcompressor", "datasets", "numpy", "safetensors")


@functools.lru_cache(maxsize=1)
def home():
    if os.environ.get("LLMOPT_HOME"):
        return Path(os.environ["LLMOPT_HOME"]).expanduser().resolve()
    here = Path.cwd().resolve()
    for folder in (here, *here.parents, Path(__file__).resolve().parents[2]):
        if (folder / "configs" / "paths.yaml").is_file():
            return folder
    raise SystemExit("configs/paths.yaml not found: run from the repository or set LLMOPT_HOME")


def load_config(name):
    """A YAML file: a path, or a name under configs/."""
    path = Path(name)
    if not path.is_file():
        path = home() / "configs" / name
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def path(key):
    """A folder of configs/paths.yaml (data, references, results, checkpoints), absolute."""
    value = os.environ.get(f"LLMOPT_{key.upper()}") or load_config("paths.yaml")[key]
    value = Path(value).expanduser()
    return value if value.is_absolute() else home() / value


def model_path(reference=None, weights=True):
    """
    The folder of the unquantized model: `reference`, else LLMOPT_MODEL, else configs/model.yaml. A folder is used as it
    is; a Hugging Face id is looked up in the local cache at the pinned revision, and downloaded if it is not there.
    weights=False: the configuration and tokenizer are enough, so the weights are not downloaded.
    """
    spec = load_config("model.yaml")
    reference = str(reference or os.environ.get("LLMOPT_MODEL") or spec["id"])
    if Path(reference).expanduser().is_dir():
        return Path(reference).expanduser().resolve()
    from huggingface_hub import snapshot_download, try_to_load_from_cache
    revision = spec.get("revision") if reference == spec["id"] else None
    # snapshot_download(local_files_only=True) would reject a snapshot without its README, such as one vLLM downloaded
    cached = try_to_load_from_cache(reference, "config.json", revision=revision)
    if isinstance(cached, str) and (_has_weights if weights else _has_tokenizer)(Path(cached).parent):
        return Path(cached).parent
    only = None if weights else ["*.json", "*.txt", "*.jinja"]
    return Path(snapshot_download(reference, revision=revision, allow_patterns=only))


def _has_tokenizer(folder):
    return (folder / "tokenizer.json").is_file() and (folder / "tokenizer_config.json").is_file()


def _has_weights(folder):
    index = folder / "model.safetensors.index.json"
    if not index.is_file():
        return any(folder.glob("*.safetensors"))
    return all((folder / f).is_file() for f in set(json.loads(index.read_text())["weight_map"].values()))


def stratum_weights():
    """{stratum: weight} of the expected traffic (configs/data.yaml)."""
    return {name: float(s["weight"]) for name, s in load_config("data.yaml")["strata"].items()}


def write_record(out_dir, name, **details):
    """<out_dir>/<name>.run.json: what ran, with which settings and package versions. Written next to every result."""
    versions = {}
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    record = {"script": Path(sys.argv[0]).name, "arguments": sys.argv[1:],
              "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
              "python": platform.python_version(), "packages": versions, **details}
    out = Path(out_dir) / f"{name}.run.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2, default=str) + "\n", encoding="utf-8")
    return out


def read_jsonl(file):
    with open(file, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(file, rows):
    Path(file).parent.mkdir(parents=True, exist_ok=True)
    with open(file, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
