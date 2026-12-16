# Stage 3: KL proxy

**How do we compare many recipes cheaply?**

A recipe is scored by the KL divergence of its next-token distribution from the BF16 model's, on the BF16 model's own text.
Fake quantization inside the BF16 model makes that possible without building a checkpoint.

```bash
python stages/03_kl_proxy/reference.py cache
python stages/03_kl_proxy/reference.py noise                         # the unit every KL is reported in
python stages/03_kl_proxy/engine_gap.py --name bf16                  # serving image
python stages/03_kl_proxy/score_recipe.py configs/ablations/block_types.yaml     # after stage 4's activation_stats.py
```

| Script | Runs on | What it does |
|---|---|---|
| [reference.py](reference.py) | GPU, `llmopt-quant` image | The BF16 model's top-128 log-probabilities, and the noise floor |
| [engine_gap.py](engine_gap.py) | GPU, `llmopt-serve` image | KL of BF16, or of a real checkpoint, through vLLM |
| [score_recipe.py](score_recipe.py) | GPU, `llmopt-quant` image | KL of fake-quantized configurations |

## For your model

- If your model is not a Qwen3.5/3.8 model, stage 4's units come first.
- Before you trust a fake-quantized score, run `pytest tests/test_formats.py` in the quantization image. It compares the formats
  with compressed-tensors.
- Plot the result with `python -m llmopt.plots tails <name> --reference bf16`.

---

[← Stage 2](../02_calibration_data/README.md) · [Tutorial, Stage 3](../../docs/tutorial.md#stage-3-fast-assessment-of-candidate-recipes-token-distribution-difference-to-bf16-and-exact-fake-quantization) · [Stage 4 →](../04_diagnosis/README.md)
