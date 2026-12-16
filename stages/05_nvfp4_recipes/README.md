# Stage 5: NVFP4 recipes

**How good can a model get with every unit in NVFP4?**

NVFP4 everywhere is the fastest recipe. Here it is built in several ways, to see whether a better algorithm alone passes the gate.

```bash
python stages/05_nvfp4_recipes/build.py --method rtn --name rtn
python stages/05_nvfp4_recipes/build.py --method gptq --name gptq
python stages/05_nvfp4_recipes/smooth_search.py                                  # then build.py --base <smoothed model>
python stages/09_build/apply_recipe.py --recipe configs/recipe_nvfp4.yaml --name b_star     # Four Over Six
```

| Script | Runs on | What it does |
|---|---|---|
| [build.py](build.py) | GPU, `llmopt-quant` image | Round-to-nearest or GPTQ with llm-compressor |
| [smooth_search.py](smooth_search.py) | GPU, `llmopt-quant` image | SmoothQuant with a strength searched per smoothing point |

## For your model

- Score each checkpoint with `stages/03_kl_proxy/engine_gap.py`, then run the benchmarks of stage 1.
- Start with round-to-nearest. In the tutorial GPTQ and smoothing lowered KL by 31 to 40% and gained no accuracy.
- [llmc_patches.py](../../src/llmopt/llmc_patches.py) corrects llm-compressor 0.14.0 for this architecture. Check which of the
  patches your model needs.

---

[← Stage 4](../04_diagnosis/README.md) · [Tutorial, Stage 5](../../docs/tutorial.md#stage-5-refining-the-recipe-and-determining-the-task-quality-latency-trade-off) · [Stage 6 →](../06_latency_model/README.md)
