# Stage 4: Diagnosis

**Where does the quantization error come from?**

Lists the matrices the serving engine really multiplies, measures their activations, and finds parts that should stay in BF16.

```bash
python stages/04_diagnosis/derive_units.py
python stages/04_diagnosis/activation_stats.py
python stages/03_kl_proxy/score_recipe.py configs/ablations/block_types.yaml     # which block type costs most
python stages/04_diagnosis/small_projection_bench.py                             # serving image
```

| Script | Runs on | What it does |
|---|---|---|
| [derive_units.py](derive_units.py) | CPU | The quantization units, from the checkpoint's headers |
| [activation_stats.py](activation_stats.py) | GPU, `llmopt-quant` image | Activation maxima per unit, and whether images and text need different scales |
| [small_projection_bench.py](small_projection_bench.py) | GPU, `llmopt-serve` image | NVFP4 against BF16 for a small matrix |

## For your model

- For another architecture, change `FUSED`, `classify()`, `input_site()` and `default_scheme()` in
  [units.py](../../src/llmopt/fq/units.py). Read in vLLM's model code which projections it fuses: they need one shared scale.
- Time every small projection: a 4-bit format can be slower than BF16 in decoding.

---

[← Stage 3](../03_kl_proxy/README.md) · [Tutorial, Stage 4](../../docs/tutorial.md#stage-4-recipe-framework-and-model-components-most-impacted-by-quantization) · [Stage 5 →](../05_nvfp4_recipes/README.md)
