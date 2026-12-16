# Stage 1: Evaluation

**Can we tell "as good as BF16" from "worse"?**

Benchmarks repeat with noise: two identical runs of the BF16 model disagreed on 160 of 4,165 items. This stage measures that
noise and fixes the pass rule ([gate.yaml](../../configs/gate.yaml)) before any quantized model is tried.

```bash
python -m llmopt.serving.launch --model bf16 --profile evaluation            # its own terminal
python stages/01_evaluation/run_benchmarks.py --name bf16_run1
python stages/01_evaluation/run_benchmarks.py --name bf16_run2
python stages/01_evaluation/gate.py --model bf16_run2 --baseline bf16_run1   # BF16 against itself: should pass
```

| Script | Runs on | What it does |
|---|---|---|
| [run_benchmarks.py](run_benchmarks.py) | CPU, next to a running server | Asks every benchmark question and scores the answers |
| [gate.py](gate.py) | CPU | The paired comparison and its verdict |

## For your model

- Add your own task to [benchmarks.py](../../src/llmopt/eval/benchmarks.py) and to `gate.yaml`. Work out the margins from your
  own BF16 noise and item counts.
- Four runs a side narrow the interval enough to judge a loss of half a point. One run cannot.
- The scorers here are simple and new. The tutorial's scores came from lmms-eval and lm-eval, so absolute scores can differ
  slightly; compare only runs of the same scorer.

---

[Tutorial, Stage 1](../../docs/tutorial.md#stage-1-lock-down-the-evaluation-procedure-and-ensure-reliability-and-reproducibility) · [Stage 2 →](../02_calibration_data/README.md)
