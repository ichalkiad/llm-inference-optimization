# Stage 14: Final checks

**Does the model hold up on long reasoning, and what goes to production?**

AIME with sampling and the full context, several passes per problem, with the server set up as it will run.

```bash
for i in 1 2 3 4; do
  python stages/01_evaluation/run_benchmarks.py --name my_model_aime$i --tasks aime24 aime25 --sampled --seed $i \
      --max-tokens 0 --concurrency 16
done                                                                     # the same with the BF16 model served
python stages/14_final_checks/long_reasoning.py --model my_model_aime{1..4} --baseline bf16_aime{1..4}
```

| Script | Runs on | What it does |
|---|---|---|
| [long_reasoning.py](long_reasoning.py) | CPU | Both models problem by problem, and how many answers were cut off |

## For your model

- Sixty problems give an interval several points wide. Treat the result as a warning light, not as a gate.
- The final server settings are the `final` profile of [serving.yaml](../../configs/serving.yaml).

---

[← Stage 13](../13_profiling/README.md) · [Tutorial, Stage 14](../../docs/tutorial.md#stage-14-last-checks-and-the-serving-configuration) · [Stage 15 →](../15_serving_optimizations/README.md)
