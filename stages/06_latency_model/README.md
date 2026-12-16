# Stage 6: Latency model

**What does a higher precision cost, in milliseconds per request?**

Upgrading one unit changes a request by well under 1%, too little to measure on a server. So vLLM's layers are timed alone, and
a small model turns the times into a cost per request of your traffic.

```bash
python stages/06_latency_model/time_layers.py
python stages/06_latency_model/time_layers.py --analyze --table reference/layer_timings.csv     # the shipped timings, CPU

# check the model on two real checkpoints
python stages/10_single_request/fixed_length.py --name b_star        # with b_star served
python stages/10_single_request/fixed_length.py --name all_fp8       # with Qwen/Qwen3.8-27B-FP8 served
python stages/06_latency_model/validate.py --baseline fixed_b_star.json --fp8 fixed_all_fp8.json
```

| Script | Runs on | What it does |
|---|---|---|
| [time_layers.py](time_layers.py) | GPU, `llmopt-serve` image | Times each unit shape in each format; `--analyze` needs no GPU |
| [validate.py](validate.py) | CPU | Compares the model's prediction with served latency |

## For your model

- Set prompt and output lengths in [application.yaml](../../configs/application.yaml) first: they decide how prefill and decoding
  are weighed.
- Timings belong to one GPU type and one vLLM version. Time again on yours.

---

[← Stage 5](../05_nvfp4_recipes/README.md) · [Tutorial, Stage 6](../../docs/tutorial.md#stage-6-refining-the-recipe-mixed-precision-and-its-cost) · [Stage 7 →](../07_upgrade_database/README.md)
