# Stage 9: Build

**Can anyone rebuild the recipe?**

One script turns a BF16 model and a recipe file into a checkpoint that vLLM serves, and checks every tensor.

```bash
python stages/04_diagnosis/activation_stats.py                   # once per model
python stages/09_build/apply_recipe.py --recipe configs/recipe.yaml --name my_model_quantized
```

| Script | Runs on | What it does |
|---|---|---|
| [apply_recipe.py](apply_recipe.py) | CPU | Builds and checks the checkpoint |

## For your model

- [recipe.yaml](../../configs/recipe.yaml) is the tutorial's result (B\*\*-20PB). It fits Qwen3.8-27B and models fine-tuned from it.
  A fine-tune needs its own activation maxima, and its own run of the gate.
- For any other model, use the recipe that stage 8 writes.

---

[← Stage 8](../08_allocation/README.md) · [Tutorial, Stage 9](../../docs/tutorial.md#stage-9-build-reproducibly-and-validate-the-recipe) · [Stage 10 →](../10_single_request/README.md)
