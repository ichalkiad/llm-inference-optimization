# Stage 10: Single request

**Which server settings make one request fastest without changing the answers?**

Compares prefix caching, speculative decoding and attention kernels, one request at a time.

```bash
python -m llmopt.serving.launch --model my_model_quantized --profile evaluation       # no speculation
python stages/10_single_request/latency.py --name no_speculation
python -m llmopt.serving.launch --model my_model_quantized --profile final            # MTP, 4 drafts, FlashInfer
python stages/10_single_request/latency.py --name mtp4
python stages/10_single_request/compare.py no_speculation mtp4
```

| Script | Runs on | What it does |
|---|---|---|
| [latency.py](latency.py) | CPU, next to a running server | Latency on your own prompts |
| [fixed_length.py](fixed_length.py) | CPU, next to a running server | Latency at fixed lengths, for comparing models |
| [compare.py](compare.py) | CPU | Two runs, prompt by prompt |

## For your model

- Change one setting at a time: every vLLM flag can be added to the launch command.
- Choose the attention backend for the steps you really run. With speculation each step checks several tokens at once.
- Repeat the accuracy check for every setting that changes the numerics.

---

[← Stage 9](../09_build/README.md) · [Tutorial, Stage 10](../../docs/tutorial.md#stage-10-tuning-for-a-single-request) · [Stage 11 →](../11_cache_precision/README.md)
