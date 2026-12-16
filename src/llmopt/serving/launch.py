"""
Starts vLLM with a profile of configs/serving.yaml.

  python -m llmopt.serving.launch --model bf16 --profile evaluation
  python -m llmopt.serving.launch --model my_checkpoint                             the "final" profile
  python -m llmopt.serving.launch --model my_checkpoint --profile under_load
  python -m llmopt.serving.launch --model my_checkpoint --max-num-seqs 64           any vLLM option, wins over the file
  python -m llmopt.serving.launch --model my_checkpoint --print                     only show the command

--model: "bf16" (configs/model.yaml), a name under the checkpoints folder, a path, or a Hugging Face id. Run it where
vLLM is installed (docker/README.md). The server's output goes to the terminal and to <results>/server/<model>_<profile>_<time>.log: later
stages read the KV-cache size and the kernel cache file from it. Stop the server with Ctrl-C.

--nsys records Nsight Systems reports: the server then waits for /start_profile and stops a capture after --nsys-steps
engine steps (stages/13_profiling). The reports are written when the server stops.
"""

import argparse
import datetime
import json
import os
import shlex
import signal
import subprocess
import sys
from pathlib import Path

from llmopt import config

SITE = Path(__file__).resolve().parent / "site"        # sitecustomize.py: installs the opt-in patches


def find_model(name):
    if name == "bf16":
        return config.model_path()
    for folder in (config.path("checkpoints") / name, Path(name).expanduser()):
        if (folder / "config.json").is_file():
            return folder.resolve()
    if name.count("/") == 1 and not name.startswith((".", "/", "~")):
        return config.model_path(name)
    raise SystemExit(f"no checkpoint {name} in {config.path('checkpoints')}, and no such folder")


def settings(profile):
    """(vLLM options, environment variables) of a profile."""
    serving = config.load_config("serving.yaml")
    if profile not in serving["profiles"]:
        raise SystemExit(f"no profile {profile}; configs/serving.yaml has {', '.join(serving['profiles'])}")
    options = {**serving["common"], **serving["profiles"][profile]}
    return options, {k: str(v) for k, v in options.pop("environment", {}).items()}


def command_line(options):
    out = []
    for name, value in options.items():
        if value is True:
            out.append(f"--{name}")
        elif value is not False and value is not None:
            out += [f"--{name}", json.dumps(value) if isinstance(value, (dict, list)) else str(value)]
    return out


def given(extra):
    """Option names on the command line, so that they replace the profile's."""
    return {a[2:].split("=")[0].replace("_", "-") for a in extra if a.startswith("--")}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                     allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--profile", default="final")
    parser.add_argument("--name", help="the model name clients see (default: the folder's name, or bf16)")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 inside a container")
    parser.add_argument("--port", default="8000")
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--nsys-steps", type=int, default=200)
    parser.add_argument("--print", action="store_true", dest="show")
    args, extra = parser.parse_known_args()
    model, (options, environment) = find_model(args.model), settings(args.profile)
    name = args.name or ("bf16" if args.model == "bf16" else model.name)
    stamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
    folder = config.path("results") / "server"
    options = {"served-model-name": name, "host": args.host, "port": args.port, **options}
    wrapper = []
    if args.nsys:
        options["profiler-config"] = {"profiler": "cuda", "max_iterations": args.nsys_steps}
        environment["VLLM_NVTX_SCOPES_FOR_PROFILING"] = "1"
        # graph-trace=node: without it a CUDA graph is one opaque event and its kernels are not recorded
        wrapper = ["nsys", "profile", "--trace=cuda,nvtx", "--cuda-graph-trace=node",
                   "--capture-range=cudaProfilerApi", "--capture-range-end=repeat:20",
                   "-o", str(folder / f"{name}_{args.profile}_{stamp}_%p")]
    options = {k: v for k, v in options.items() if k not in given(extra)}
    command = [*wrapper, "vllm", "serve", str(model), *command_line(options), *extra]
    if environment.get("LLMOPT_XQA_SPLIT"):
        environment["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SITE), os.environ.get("PYTHONPATH")]))
    print(" ".join([*(f"{k}={shlex.quote(v)}" for k, v in environment.items()), shlex.join(command)]), flush=True)
    if args.show:
        return
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"{name}_{args.profile}_{stamp}.log"
    with open(log, "w", encoding="utf-8") as handle:
        handle.write(shlex.join(command) + "\n")
        server = subprocess.Popen(command, env={**os.environ, **environment}, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, errors="replace")
        signal.signal(signal.SIGTERM, lambda *_: server.terminate())
        signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl-C reaches the server too: let it shut down, keep logging
        for line in server.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            handle.write(line)
            handle.flush()
        code = server.wait()
    print(f"server stopped (exit code {code}); log: {log}")
    sys.exit(max(code, 0))


if __name__ == "__main__":
    main()
