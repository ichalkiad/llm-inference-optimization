# Stage 2: Calibration data

**Which inputs represent the traffic the model will serve?**

Builds two disjoint sets: calibration (activation scales) and scoring (KL). Prompts and images come from public datasets and
from your application; the BF16 model writes every response.

```bash
python stages/02_calibration_data/build_eval_index.py
python stages/02_calibration_data/select_prompts.py
python -m llmopt.serving.launch --model bf16 --profile evaluation --max-model-len 34816       # its own terminal
python stages/02_calibration_data/generate_responses.py
python stages/02_calibration_data/finalize.py
```

| Script | Runs on | What it does |
|---|---|---|
| [build_eval_index.py](build_eval_index.py) | CPU, network | Indexes the benchmarks, so that no calibration prompt overlaps one |
| [select_prompts.py](select_prompts.py) | CPU, network | Draws and filters candidates per stratum |
| [generate_responses.py](generate_responses.py) | CPU, next to a running server | Writes missing questions and every response |
| [finalize.py](finalize.py) | CPU | Keeps good records, fills the quotas, prints output lengths |

## For your model

- Put your prompts into `examples/application/` ([format](../../examples/application/README.md)) and your traffic into
  [application.yaml](../../configs/application.yaml).
- Set the strata and their weights in [data.yaml](../../configs/data.yaml) to your traffic. Drop image strata for a text model.
- Check every dataset's licence for your use ([NOTICE.md](../../NOTICE.md)). `xlam` is gated: accept its terms and set `HF_TOKEN`.

---

[← Stage 1](../01_evaluation/README.md) · [Tutorial, Stage 2](../../docs/tutorial.md#stage-2-calibration-data-for-quantization-algorithms-that-require-them) · [Stage 3 →](../03_kl_proxy/README.md)
