# Docker images

| Image | For | Contents |
|---|---|---|
| `llmopt-serve` | Stages 1, 3 (`engine_gap.py`), 4 (`small_projection_bench.py`), 6, 10 to 15: everything that runs vLLM | `vllm/vllm-openai:v0.29.0-cu129` |
| `llmopt-quant` | Stages 3 to 7 and 9: everything that runs the Hugging Face model or llm-compressor | The same, plus llm-compressor 0.14.0 |

llm-compressor 0.14.0 needs a newer `compressed-tensors` than the serving image has, hence two images. Stages 2, 8 and the
analysis scripts run on any machine with Python (`pip install -e ".[data]"`).

```bash
docker build -f docker/Dockerfile --target serve -t llmopt-serve .
docker build -f docker/Dockerfile --target quant -t llmopt-quant .

# one shell for both images; run it from the repository folder
run() {
  image=$1; shift
  mkdir -p .cache/home
  docker run --rm -it --gpus all --ipc=host --network=host --user "$(id -u):$(id -g)" \
    -e HF_TOKEN -v "$PWD":/work -v "$PWD/.cache":/cache "$image" "$@"
}

run llmopt-serve python3 -m llmopt.serving.launch --model bf16 --profile evaluation
run llmopt-quant python3 stages/03_kl_proxy/reference.py
```

- To reuse models you already have, mount your Hugging Face cache over `/cache/huggingface`.
- `/cache` must persist between runs. It holds FlashInfer's tuned kernels: without them each start tunes again, and the
  outputs change in their last bits ([seed_tactics.py](../stages/13_profiling/seed_tactics.py)).
- `--network=host` makes the server reachable at `127.0.0.1:8000`, where the client scripts look for it. The launcher
  listens on `127.0.0.1` only; `--host 0.0.0.0` opens it to the network, without authentication.
- Profiling (`--nsys`) needs the `nsys` program, which the image does not have. Mount an Nsight Systems CLI from the host and
  put it in front of the image's path: `-v /opt/nvidia/nsight-systems-cli:/opt/nsys:ro` and
  `-e PATH=/opt/nsys/<version>/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin`.
  Tested with version 2026.5.1.
