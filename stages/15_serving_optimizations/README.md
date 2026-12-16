# Stage 15: Serving optimizations

**What holds back a loaded step, and can it be removed?**

Two opt-in changes gave +28% output tokens/s at 32 requests in the tutorial: cutting every request's attention into 12 pieces,
and keeping the recurrent state in BF16.

```bash
python stages/15_serving_optimizations/split_bench.py                    # the best number of pieces for your lengths
python -m llmopt.serving.launch --model my_model_fp8_draft --profile under_load
```

| Script | Runs on | What it does |
|---|---|---|
| [split_bench.py](split_bench.py) | GPU, `llmopt-serve` image | Times the decode attention kernel against the number of pieces |

## For your model

- **The BF16 state costs some accuracy.** On its own it failed the tutorial's gate over five runs (−0.69 pp [−1.10, −0.27]). Run
  your gate with it before you use it.
- **The split needs a shared prompt prefix to pay off under load.** The tutorial's requests share about 8K tokens of instructions,
  which the GPU keeps in its cache. Without a shared prefix, 32 long requests are limited by memory bandwidth and one piece was
  as fast as 12. Give the length of your shared instructions with `split_bench.py --prefix-tokens`.
- To go back, serve with `--profile final`.
- The split is a patch of one FlashInfer function
  ([llmopt_xqa_split.py](../../src/llmopt/serving/site/llmopt_xqa_split.py)), tested with FlashInfer 0.6.18. After an upgrade,
  check the server log to see that it is active.

---

[← Stage 14](../14_final_checks/README.md) · [Tutorial, Stage 15](../../docs/tutorial.md#stage-15-serving-optimizations-on-the-rtx-pro-6000)
