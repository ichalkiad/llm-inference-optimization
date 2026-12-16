# Stage 11: Cache precision

**Can the KV cache and the recurrent state use fewer bytes?**

Both decide how many requests fit in memory at once. On a hybrid model their precision also changes how prefix caching works.

```bash
python stages/03_kl_proxy/engine_gap.py --name final --model workspace/checkpoints/my_model_quantized \
    --engine-args '{"attention_backend": "FLASHINFER"}'
python stages/03_kl_proxy/engine_gap.py --name state_bf16 --model workspace/checkpoints/my_model_quantized \
    --engine-args '{"attention_backend": "FLASHINFER", "mamba_ssm_cache_dtype": "bfloat16"}'
python stages/11_cache_precision/compare_kl.py final state_bf16
python stages/11_cache_precision/capacity.py workspace/results/server/<log of a server start>
```

| Script | Runs on | What it does |
|---|---|---|
| [compare_kl.py](compare_kl.py) | CPU | The KL difference of two engine settings, with intervals |
| [capacity.py](capacity.py) | CPU | How many requests fit, from a server log |

## For your model

- KL comes from one pass over fixed text and misses errors that build up while decoding. Run the gate too, with several runs.
- A model without recurrent layers has only the KV cache to decide (`--kv-cache-dtype fp8`).

---

[← Stage 10](../10_single_request/README.md) · [Tutorial, Stage 11](../../docs/tutorial.md#stage-11-kv-cache-and-gdn-state-precision) · [Stage 12 →](../12_load/README.md)
