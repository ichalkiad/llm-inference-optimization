"""
Layer timings and the request cost model.

Timings (GPU, serving image): a layer is timed as vLLM runs it. measure() builds vLLM's own linear layer from a
compressed-tensors config, so activation quantization and the matrix-multiplication kernel are the ones vLLM dispatches
on this GPU, after FlashInfer's autotuner has run over the measured batch sizes. Calls are captured in a CUDA graph that
cycles through enough copies of the layer to exceed the L2 cache: in a real decode step every weight comes from memory.
Weights hold random values of the right format; timings do not depend on them.

Cost model (CPU): CostModel turns the timings into milliseconds per request for a change of one unit's format.
"""

import csv
import json
import math
import statistics
import subprocess
from pathlib import Path

SCHEMES = ("nvfp4", "fp8_channel", "fp8_block", "bf16", "w4a16")
DECODE_M = (1, 2, 4)
PREFILL_M = (256, 1024, 2048, 4096, 8192)
L2_BYTES = 128 * 2**20                 # RTX PRO 6000 Blackwell


# --- timings ----------------------------------------------------------------------------------------------------------

def _quant_config(scheme):
    """A compressed-tensors quantization_config with one group for every Linear; None for BF16."""
    if scheme == "bf16":
        return None
    if scheme == "w4a16":              # INT4 weights, BF16 activations: a check, slower than NVFP4 in prefill
        from compressed_tensors.quantization import preset_name_to_scheme
        group = {**json.loads(preset_name_to_scheme("W4A16", ["Linear"]).model_dump_json()),
                 "format": "pack-quantized", "targets": ["re:.*"]}
    else:
        from llmopt.checkpoint import config_group
        group = config_group(scheme, ["re:.*"])
    return {"quant_method": "compressed-tensors", "format": group["format"], "config_groups": {"group_0": group},
            "ignore": [], "quantization_status": "compressed", "kv_cache_scheme": None}


def build_layer(scheme, n, k):
    """vLLM's linear layer with K inputs and N outputs in a scheme, random weights, ready to run; and what vLLM chose."""
    import torch
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig
    config = _quant_config(scheme)
    with torch.device("cuda"):
        layer = ReplicatedLinear(k, n, bias=False, params_dtype=torch.bfloat16, disable_tp=True,
                                 quant_config=CompressedTensorsConfig.from_config(config) if config else None,
                                 prefix="model.layers.0.mlp.down_proj")
    generator = torch.Generator(device="cuda").manual_seed(0)
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            data = parameter.data
            if name == "weight_shape":
                data.copy_(torch.tensor([n, k], dtype=data.dtype))
            elif data.dtype in (torch.uint8, torch.int32, torch.int64):
                info = torch.iinfo(data.dtype)
                data.copy_(torch.randint(info.min, info.max, data.shape, dtype=data.dtype, device="cuda",
                                         generator=generator))
            elif data.dtype == torch.float8_e4m3fn:
                values = torch.randn(data.shape, device="cuda", generator=generator)
                data.copy_((values.abs() + 0.5 if "scale" in name else values).to(data.dtype))
            elif "global_scale" in name:
                data.fill_(1.0)
            elif "scale" in name:
                data.fill_(0.01)
            else:
                data.normal_(0.0, 0.02, generator=generator)
    layer.quant_method.process_weights_after_loading(layer)
    implementation = getattr(layer, "scheme", None)
    attributes = ("kernel", "fp8_linear", "linear_kernel", "w8a8_block_fp8_linear")
    kernel = next((type(getattr(implementation, a)).__name__ for a in attributes if hasattr(implementation, a)), "")
    return layer, {"implementation": type(implementation or layer.quant_method).__name__, "kernel": kernel,
                   "weight_bytes": sum(p.numel() * p.element_size() for p in layer.parameters())}


def autotune(layer, k, batch_sizes):
    """FlashInfer's autotuner over the measured batch sizes, as vLLM runs it at startup. Without it the kernels fall back
    to heuristic tactics, which can be much slower."""
    import torch
    import vllm.utils.flashinfer as flashinfer
    with torch.inference_mode(), flashinfer.autotune(tune_mode=True):
        for m in sorted(batch_sizes, reverse=True):
            layer(torch.randn(m, k, dtype=torch.bfloat16, device="cuda"))
    torch.cuda.synchronize()


def time_calls(layers, m, k, calls, trials):
    """Median microseconds per call; each trial replays a CUDA graph that calls the layers in turn."""
    import torch
    x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
    with torch.no_grad():
        for layer in layers * 2:
            layer(x)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for layer in layers:
                layer(x)
        replays, times = max(1, math.ceil(calls / len(layers))), []
        graph.replay()
        torch.cuda.synchronize()
        for _ in range(trials):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(replays):
                graph.replay()
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end) * 1000.0 / (replays * len(layers)))
    return statistics.median(times)


def gpu_state():
    query = "name,driver_version,clocks.sm,clocks.mem,power.draw,temperature.gpu"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], capture_output=True,
                         text=True, check=False).stdout.strip().splitlines()
    return dict(zip(query.split(","), (v.strip() for v in out[0].split(",")))) if out else {}


def measure(shapes, schemes, batch_sizes, model_path, calls=500, trials=5, max_copies=16):
    """Yields one row per shape, scheme and batch size M. shapes: {(N, K): {"decode_only": bool, ...}}; decode_only for
    lm_head, whose logits vLLM computes for the sampled positions only."""
    import torch
    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    torch.set_default_dtype(torch.bfloat16)        # as vLLM's loader does: FP8 layers take their output dtype from it
    config = VllmConfig(model_config=ModelConfig(model=str(model_path), dtype="bfloat16"))
    with set_current_vllm_config(config):
        init_distributed_environment(world_size=1, rank=0, local_rank=0, backend="nccl",
                                     distributed_init_method="tcp://127.0.0.1:29591")
        initialize_model_parallel(1, 1)
        for (n, k), info in sorted(shapes.items()):
            ms = [m for m in batch_sizes if not (info.get("decode_only") and m > max(DECODE_M))]
            for scheme in schemes:
                layer, chosen = build_layer(scheme, n, k)
                copies = max(1, min(max_copies, math.ceil(4 * L2_BYTES / chosen["weight_bytes"])))
                layers = [layer] + [build_layer(scheme, n, k)[0] for _ in range(copies - 1)]
                autotune(layer, k, ms)
                for m in ms:
                    yield {"N": n, "K": k, "scheme": scheme, "M": m, "us": time_calls(layers, m, k, calls, trials),
                           "copies": copies, "implementation": chosen["implementation"], "kernel": chosen["kernel"]}
                del layers, layer
                torch.cuda.empty_cache()


# --- cost model -------------------------------------------------------------------------------------------------------

def interpolate(times, m):
    """The time at M from measured {M: time}, log-log between the nearest measured points."""
    if m in times:
        return times[m]
    lower = max((x for x in times if x < m), default=min(times))
    upper = min((x for x in times if x > m), default=max(times))
    if lower == upper:
        return times[lower] * m / lower
    w = (math.log(m) - math.log(lower)) / (math.log(upper) - math.log(lower))
    return math.exp(math.log(times[lower]) * (1 - w) + math.log(times[upper]) * w)


class CostModel:
    """
    Milliseconds per request, averaged over the application's request mix (configs/application.yaml):

      cost of a format = sum over the prompt's prefill chunks of t(M = chunk) + output tokens x t(M = 1)

    for one request at a time, without speculative decoding. lm_head runs at the sampled positions only: no prefill term.
    """

    def __init__(self, table, application):
        self.times = {}
        with open(table, encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                key = (int(row["N"]), int(row["K"]), row["scheme"])
                self.times.setdefault(key, {})[int(row["M"])] = float(row["us"])
        self.requests, self.chunk = application["requests"], int(application["prefill_chunk_tokens"])

    def chunks(self, prompt_tokens):
        full, rest = divmod(prompt_tokens, self.chunk)
        return [self.chunk] * full + ([rest] if rest else [])

    def request_ms(self, shape, scheme, baseline, quantile="p50", decode_only=False):
        """Time added per request when a unit of this shape (N, K) runs `scheme` instead of `baseline`."""
        new, old = self.times[(*shape, scheme)], self.times[(*shape, baseline)]
        total = 0.0
        for r in self.requests.values():
            prefill = 0.0 if decode_only else sum(interpolate(new, c) - interpolate(old, c)
                                                  for c in self.chunks(r["prompt_tokens"]))
            total += r["share"] * (prefill + r["output_tokens"][quantile] * (new[1] - old[1]))
        return total / 1000

    def best_fp8(self, units):
        """(the FP8 variant with the lower total over all units, {variant: ms per request with every unit in it})."""
        totals = {v: sum(self.request_ms((u["N"], u["K"]), v, "nvfp4") for u in units)
                  for v in ("fp8_channel", "fp8_block")}
        return min(totals, key=totals.get), totals


def request_time(fixed_length, application, quantile="p50", metric="e2e_s"):
    """Seconds per request over the request mix, from a fixed-length measurement (stages/10_single_request)."""
    cases = json.loads(Path(fixed_length).read_text(encoding="utf-8"))["cases"]
    return sum(r["share"] * cases[f"{name}:{r['output_tokens'][quantile]}"][metric]
               for name, r in application["requests"].items())
