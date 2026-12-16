# Stage 12: Load

**How fast is the server with many requests at once, and how much traffic can it take?**

Sends your request mix at fixed concurrency and at random arrival times, and reports only the steady state.

```bash
python stages/12_load/make_requests.py
python -m llmopt.serving.launch --model my_model_quantized --profile final            # its own terminal
python stages/12_load/load_test.py --name my_model --concurrency 1 8 16 32 40
python stages/12_load/load_test.py --name my_model --rates 0.2 0.4 0.6 0.8
python stages/12_load/analyse.py my_model
python -m llmopt.plots load workspace/results/load/my_model.csv
```

| Script | Runs on | What it does |
|---|---|---|
| [make_requests.py](make_requests.py) | CPU | The request file, in your mix |
| [load_test.py](load_test.py) | CPU, next to a running server | Closed-loop and random-arrival load |
| [analyse.py](analyse.py) | CPU | Throughput and latency per point |

## For your model

- Set the mix in [application.yaml](../../configs/application.yaml). The 12 invented example prompts are too few: repeated
  prompts come from the cache and look too fast. `make_requests.py` warns about it.
- Identical server starts differ by about 5%. Compare settings within one session and repeat the baseline.
- The tutorial's load numbers came from GuideLLM 0.8.1. This client is a small replacement and measures the same quantities.

---

[← Stage 11](../11_cache_precision/README.md) · [Tutorial, Stage 12](../../docs/tutorial.md#stage-12-serving-the-recipe-under-load) · [Stage 13 →](../13_profiling/README.md)
