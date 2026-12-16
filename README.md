# LLM inference optimization

How to quantize a large language model so that it stays as good as the original, and then serve it fast. The repository has
two parts:

- **[The tutorial](docs/tutorial.md)** follows one project from start to finish: Qwen3.8-27B, a vision-language model with
  hybrid attention, on one NVIDIA RTX PRO 6000 Blackwell GPU with vLLM.
- **[The pipeline](stages)** is the code of each step, for you to run with your model and your prompts.

The main idea: decide first how you will recognize a model that is "as good as the original", then take the fastest
configuration that passes.

## What came out of it

| | Original (BF16) | Quantized | Quantized, tuned for load (opt-in) |
|---|---|---|---|
| Language model weights | 16-bit | 127 units in NVFP4 (4-bit), 129 in FP8 | the same |
| Checkpoint | 55.6 GB | 22.6 GB | the same |
| Accuracy against BF16, 4,165 benchmark items (90% interval) | | −0.43 pp [−0.88, +0.02], four runs | −0.41 pp [−0.98, +0.16], one run |
| Output tokens/s, 1 request | | 149 | 154 |
| Output tokens/s, 32 requests at once | | 986 | 1,265 |

The accuracy of the quantized model was measured before its small draft layer was quantized too, which does not change the
outputs (tutorial, Stage 13). The opt-in configuration stores the recurrent state in 16 bits. That setting on its own failed the
±1 pp gate over five runs, so test it on your tasks first (Stage 15).

## Try it without a GPU

Needs Python 3.10 or newer. The tables in [reference/](reference/README.md) are the tutorial's own measurements.

```bash
git clone https://github.com/ichalkiad/llm-inference-optimization.git
cd llm-inference-optimization
pip install -e ".[plots]"

# does the final recipe pass the quality gate?
python stages/01_evaluation/gate.py --scores reference/benchmark_runs.csv \
    --model RC1_run1 RC1_run2 RC1_run3 RC1_run4 --baseline BF16_run1 BF16_run2 BF16_run3 BF16_run4

# which units deserve FP8, for a budget of 2, 5, 10 or 20% more latency?
python stages/08_allocation/allocate.py --reference

# throughput against concurrency, with and without speculative decoding
python -m llmopt.plots load reference/load_tests.csv --by mtp_k \
    --where kv_cache=bf16 gdn_state=fp32 max_num_seqs=256
```

## Run the pipeline

| Stage | Question |
|---|---|
| [1. Evaluation](stages/01_evaluation/README.md) | Can we tell "as good as BF16" from "worse"? |
| [2. Calibration data](stages/02_calibration_data/README.md) | Which inputs represent the traffic the model will serve? |
| [3. KL proxy](stages/03_kl_proxy/README.md) | How do we compare many recipes cheaply? |
| [4. Diagnosis](stages/04_diagnosis/README.md) | Where does the quantization error come from? |
| [5. NVFP4 recipes](stages/05_nvfp4_recipes/README.md) | How good can a model get with every unit in NVFP4? |
| [6. Latency model](stages/06_latency_model/README.md) | What does a higher precision cost? |
| [7. Upgrade database](stages/07_upgrade_database/README.md) | What does each unit's upgrade buy? |
| [8. Allocation](stages/08_allocation/README.md) | Which units run in FP8 for a given latency budget? |
| [9. Build](stages/09_build/README.md) | Can anyone rebuild the recipe? |
| [10. Single request](stages/10_single_request/README.md) | Which server settings make one request fastest? |
| [11. Cache precision](stages/11_cache_precision/README.md) | Can the caches use fewer bytes? |
| [12. Load](stages/12_load/README.md) | How fast is it with many requests at once? |
| [13. Profiling](stages/13_profiling/README.md) | Where does the time of a loaded step go? |
| [14. Final checks](stages/14_final_checks/README.md) | Does it hold up on long reasoning, and what ships? |
| [15. Serving optimizations](stages/15_serving_optimizations/README.md) | What holds back a loaded step? |

Stages 1 to 9 find and build the recipe. Stages 10 to 15 tune the server, and also work with a checkpoint you already have.

**You need**

- an NVIDIA Blackwell GPU, for NVFP4 serving. All timings here come from an RTX PRO 6000 (96 GB); the BF16 model alone takes
  56 GB;
- Docker with the NVIDIA container toolkit: [docker/](docker/README.md) builds one image for serving and one for quantization,
  with pinned versions;
- disk space for the BF16 model and for each checkpoint you build (about 20 GB each).

**Start here**

1. Put your own prompts into [examples/application/](examples/application/README.md), and your request mix and lengths into
   [configs/application.yaml](configs/application.yaml). As shipped, the pipeline runs on 12 invented prompts. They show that
   it works, but they are too few to choose a recipe with.
2. Choose the calibration mix in [configs/data.yaml](configs/data.yaml) and the pass rule in
   [configs/gate.yaml](configs/gate.yaml).
3. Follow the stage READMEs in order. Results go to `workspace/`, which git ignores.

## Use it with another model

| Your model | What to change |
|---|---|
| Fine-tuned from Qwen3.8-27B | Nothing in the code. Use [recipe.yaml](configs/recipe.yaml) with your model's own activation maxima (stage 4), then run the gate |
| Another Qwen3.5 or Qwen3.8 size | [model.yaml](configs/model.yaml), and run all stages: the recipe and timings do not carry over |
| Another architecture | Also the unit definitions in [units.py](src/llmopt/fq/units.py): which projections your serving engine fuses, and where their inputs come from. Review [llmc_patches.py](src/llmopt/llmc_patches.py) and the cache arithmetic of stage 11 |

The gate (stage 1), the data pipeline (2) and the load test (12) do not depend on the architecture.

## Good to know

- The tutorial's scores come from lmms-eval and lm-eval, and its load tests from GuideLLM 0.8.1. The scripts here are new,
  smaller replacements, so your numbers can differ slightly.
- The tutorial's application prompts are private and not included. Their lengths are given rounded.
- Versions matter: vLLM 0.29.0, FlashInfer 0.6.18, llm-compressor 0.14.0, CUDA 12.9. Two parts rely on library internals and need
  a check after an upgrade: `llmc_patches.py` and the attention patch of stage 15.

## Layout

```
docs/        the tutorial and its figures
stages/      one folder per stage: scripts and a README
src/llmopt/  the shared package: fake quantization, KL, cost model, data, evaluation, serving
configs/     everything you are expected to change
examples/    invented application prompts
reference/   the tutorial's measured tables
docker/      serving and quantization images
tests/       run with: pip install -e ".[dev]" && pytest; without PyTorch some are skipped
```

## Licence

Apache-2.0 ([LICENSE](LICENSE)). Models, datasets and methods that the pipeline uses are credited in [NOTICE.md](NOTICE.md);
they have their own licences.
