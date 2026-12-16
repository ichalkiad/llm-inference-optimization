# Stage 8: Allocation

**Which units run in FP8 for a given latency budget?**

Ranks units by KL removed per millisecond and fills several budgets from the top of the list.

```bash
python stages/08_allocation/allocate.py --reference                      # with the shipped tables, CPU
python stages/08_allocation/allocate.py --budgets 2 5 10 20              # with yours
python stages/07_upgrade_database/build_database.py --checkpoint workspace/checkpoints/b_star \
    --recipes workspace/results/allocation/allocation_*.yaml
```

| Script | Runs on | What it does |
|---|---|---|
| [allocate.py](allocate.py) | CPU | The ranking, and one recipe file per budget |

## For your model

- Build each budget's recipe with stage 9 and run stage 1's gate on it. The cheapest one that passes wins.
- Budgets are percentages of the all-NVFP4 recipe's request time. `--budgets 0` writes that recipe, so that you can build and
  time it; until then its time is estimated.
- Also test what the ranking leaves out, such as `lm_head` (`--lm-head bf16`).

---

[← Stage 7](../07_upgrade_database/README.md) · [Tutorial, Stage 8](../../docs/tutorial.md#stage-8-allocate-fp8-precision-measure-and-select-units-to-upgrade) · [Stage 9 →](../09_build/README.md)
