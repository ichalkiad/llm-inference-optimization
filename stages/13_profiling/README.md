# Stage 13: Profiling

**Where does the time of a loaded decoding step go?**

Reads a profiler trace of the server under load, and puts the draft layer in FP8.

```bash
python -m llmopt.serving.launch --model my_model_quantized --profile final --nsys     # its own terminal
python stages/12_load/load_test.py --name profile --concurrency 32 --profile-after 60
# stop the server with Ctrl-C: it writes the report when it ends
python stages/13_profiling/step_inventory.py workspace/results/server/<report>.nsys-rep

python stages/13_profiling/quantize_draft_layer.py --source my_model_quantized --name my_model_fp8_draft
```

| Script | Runs on | What it does |
|---|---|---|
| [step_inventory.py](step_inventory.py) | CPU, needs `nsys` | Time per kernel category in a decoding step |
| [quantize_draft_layer.py](quantize_draft_layer.py) | CPU | The MTP draft layer in FP8 |
| [seed_tactics.py](seed_tactics.py) | CPU | Gives two servers the same FlashInfer kernels, for exact comparisons |

## For your model

- Profile at the concurrency you serve. The bottleneck at one request is a different one.
- Before comparing outputs of two checkpoints, run `seed_tactics.py`: a new checkpoint tunes its own kernels, which changes
  the last bits.

---

[← Stage 12](../12_load/README.md) · [Tutorial, Stage 13](../../docs/tutorial.md#stage-13-profiling-under-load-and-quantizing-the-mtp-draft-layer) · [Stage 14 →](../14_final_checks/README.md)
