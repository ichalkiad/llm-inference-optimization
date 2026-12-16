# Measured tables

Small result tables behind the tutorial, so that the decision steps run without a GPU. Qwen3.8-27B on one RTX PRO 6000
Blackwell (96 GB), vLLM 0.29.0, FlashInfer 0.6.18, CUDA 12.9.

| File | What it holds | Read by |
|---|---|---|
| `units.json` | The model's quantization units: members, shapes, default format | `llmopt.fq.units.base_units` |
| `layer_timings.csv` | Microseconds per call of vLLM's linear layer, by shape (N × K), format and tokens per call (M) | stages 6, 8 |
| `unit_gains.csv` | KL to BF16 removed by upgrading one unit of B\* from NVFP4 to FP8, overall and per stratum. `lm_head` is the opposite step, BF16 to NVFP4, hence negative | stage 8 |
| `fixed_length_b_star.json`, `fixed_length_b_star_star.json` | Time per request of B\* and of B\*\* (B\* with an NVFP4 `lm_head`) at fixed lengths (medians; one request at a time, no speculation) | stage 8 |
| `benchmark_runs.csv` | 1/0 per item and run on the four decision tasks: BF16, B\* and RC1 (= B\*\*-20PB) four runs each, RC2 in its final and its under-load configuration one run each. Empty: the request failed | stage 1 (`gate.py --scores`) |
| `load_tests.csv` | Every steady-state load point of stage 12 (RC1). Rows with equal settings are separate server starts | stage 12 |
| `attention_splits.csv` | Microseconds per decode attention call, by batch size and number of splits | stage 15 |

The application prompts behind these numbers are private. Their lengths are given rounded (about 8K and 22K tokens), and
timings at the exact lengths differ from those at the rounded ones by well under 1%.

```bash
python stages/01_evaluation/gate.py --scores reference/benchmark_runs.csv \
    --model RC1_run1 RC1_run2 RC1_run3 RC1_run4 --baseline BF16_run1 BF16_run2 BF16_run3 BF16_run4
python stages/08_allocation/allocate.py --reference
```
