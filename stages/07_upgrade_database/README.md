# Stage 7: Upgrade database

**What does each unit's upgrade buy?**

Upgrades one unit at a time from NVFP4 to FP8 inside the quantized model and measures how much KL it removes.

```bash
python stages/07_upgrade_database/build_database.py --checkpoint workspace/checkpoints/b_star
python stages/07_upgrade_database/build_database.py --checkpoint workspace/checkpoints/b_star --random-sets 20
```

| Script | Runs on | What it does |
|---|---|---|
| [build_database.py](build_database.py) | GPU, `llmopt-quant` image | Gains per unit, of random sets, or of recipe files |

## For your model

- Plan about 2.3 minutes per unit on an RTX PRO 6000 (9.9 hours for 256 units) and about 46 GB of host memory. The script
  resumes where it stopped.
- The gains rank the units well, but they do not add up. Measure every allocation as a whole.

---

[← Stage 6](../06_latency_model/README.md) · [Tutorial, Stage 7](../../docs/tutorial.md#stage-7-mixed-precisions-quality-latency-trade-off) · [Stage 8 →](../08_allocation/README.md)
