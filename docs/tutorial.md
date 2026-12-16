# Quantization and inference optimization of Qwen3.8-27B VLM

**Names.** B\* = B-RTN-46, the best recipe with every unit in NVFP4. B\*\* = B\* with an NVFP4 `lm_head`.
B\*\*-xPB = B\*\* with its most cost-effective units upgraded to FP8 within a budget of x% of its latency. RC1 is the
release candidate, identical to B\*\*-20PB. RC2 = RC1 with its MTP draft layer in FP8 (Stage 13), the model this tutorial ends with.

**How to read this.** Each stage answers one question and has a folder with its scripts, [stages/](../stages). The numbers
come from one project: Qwen3.8-27B on one RTX PRO 6000 Blackwell. Its application prompts are private, so they appear here
only as "a short (about 8K tokens) and a long (about 22K tokens) application prompt", and the repository ships
[invented examples](../examples/application/README.md) in their place. The benchmark scores come from lmms-eval and lm-eval,
and the load tests from GuideLLM 0.8.1. The scripts in this repository replace these tools with small clients of their own, so
your numbers can differ slightly even on the same hardware.

## Context

The purpose of this work is first, to develop a quantization recipe for a multimodal VLM (Qwen3.8-27B), which comprises a vision encoder and a 64-layer decoder, 16 layers of which use full attention, while the remaining 48 use Gated DeltaNet (GDN), a linear-attention layer with a recurrent state. The model comes with a Multi-Token Prediction layer, which functions as a built-in draft model for speculative decoding. Second, the quantized model will be deployed on a workstation with one NVIDIA RTX PRO 6000 Blackwell GPU (96 GB, SM120) and will be served with the vLLM (0.29.0) inference engine. Production deployment assumes application prompts of two kinds, a short one (about 8K tokens) and a long one (about 22K tokens), traffic equally split between the two, which share an instruction prefix of about 8K tokens. Note the model will be addressing a broad range of concurrent request types, including multimodal (text, image, charts) inputs or chat-based interaction.

*The main goal is to be able to serve the quantized model, performing equivalently to the unquantized BF16 version in a set of given benchmark tasks, and have it manage up to 32 concurrent requests reliably.* The challenge, therefore, arises from:

- Equivalent performance: first we specify it to +/- 1 percentage point difference of the BF16's score - note, however, that this scale is about the size of the benchmark's own run-to-run noise.
- Speed: what is important is end-to-end time on production prompts, which depends on the selected hardware, kernels, prompt lengths and how
  long the model thinks - therefore, the relationship between quantization precision format and performance/latency is non-linear: for example, if a quantized model's answers are 20% longer, a 20% smaller TPOT will eventually be cancelled out.

Taking this into account, an evaluation framework had to be carefully designed, which is as important as selecting the appropriate quantization precision and algorithm: the rigorous, systematic analysis is the major part of this work versus the smaller technical innovations in the algorithms.

### The pipeline at a glance

| Stage | Question | Output that feeds the next stage |
|---|---|---|
| 0. First look (the existing protocol) | Where do existing checkpoints stand, and does the benchmark harness work? | Harness fixes, and the settings Stage 1 audits |
| 1. Trustworthy evaluation | Can we tell "equivalent" from "worse"? | A pass/fail gate calibrated on BF16's own noise |
| 2. Data | What inputs represent production? | Calibration and scoring sets in nine weighted strata |
| 3. A fast proxy | How do we compare many candidates cheaply? | A KL-to-BF16 screen in noise-floor units, and exact fake quantization |
| 4. Diagnosis | Where does the error come from? | The recipe frame: what stays BF16, what calibration must cover |
| 5. Zero-cost recipes | How good can all-NVFP4 get? | B\*, and the finding that it fails the gate |
| 6. Mixed formats and their cost | Can we serve NVFP4 + FP8, and what does each upgrade cost? | A validated latency cost model |
| 7. The gain of each upgrade | What does each unit's upgrade buy? | A ranked list of units |
| 8. Allocations and selection | What is the cheapest mix that passes? | The recipe, B\*\*-20PB |
| 9. Build and validate | Can anyone rebuild it, and does the build ship? | RC1, a build script, a validation report |
| 10. One request fast | Which engine settings make one request fastest without changing quality? | Prefix caching, MTP speculative decoding, FlashInfer |
| 11. Cache precisions | Can the KV cache and recurrent state use fewer bytes? | Their quality cost and memory gain; neither adopted at this stage (the BF16 state returns in Stage 15, recommended under load) |
| 12. Under load | How fast at many requests at once, and how much traffic can it take? | Throughput and latency per band; request limit 40 |
| 13. Profiling and the draft layer | Where does a step's time go, and can the draft layer be quantized? | Bottlenecks per load; fusion not pursued; RC2 (FP8 draft layer) |
| 14. Final checks (AIME) | Does it hold on long reasoning, and what ships? | The `final` profile of [serving.yaml](../configs/serving.yaml) |
| 15. Serving optimizations | What holds back a loaded step, and can it be removed? | Two opt-in changes recommended under load, +28% output at 32 requests; what to try next |

The decision rule, fixed before any recipe was tried: **the final recipe is the fastest configuration that passes the
gate**, speed measured end to end on production prompts. KL narrows the field, the benchmarks decide, latency picks
among those that pass.

---

## Stage 0. First look at recipes, benchmarks and task harnesses

First, existing recipes are investigated using the evaluation harness, aiming to have an idea of what each precision achieves in the tasks and whether any modifications or settings (e.g. token budget, chat or raw completions, thinking, timeouts) are needed in the task harnesses.

The initial evaluation protocol (tasks, harnesses) is: lmms-eval on MMMU, MMStar, OCRBench and RealWorldQA, lm-eval on AIME 2024/25. Serving settings: vLLM 0.29.0 with a 16,384-token context, up to 15,000 generated tokens, greedy decoding, thinking on. Each identified recipe model checkpoint is served and evaluated as specified in the recipe, namely with an FP8 KV cache for most of them.

The selected recipes were run once using the evaluation protocol. As expected, the existing checkpoints lose quality against the BF16 (particularly on the multimodal MMMU); however, the key findings actually are:

- Some of the recipes completely drop certain modules, rendering Qwen to an LLM with no multimodal capabilities
- Raw completions do not work for a thinking chat model: requests were sent to `/v1/completions`, AIME prompts had no chat-turn
  boundary, and the model kept generating tokens until the budget ran out.
- A stopping string interrupted the thinking mode: AIME's `"\nProblem:"` stop matched where the model restated the problem
  inside its own thinking trace, so the generation stopped after about 20 tokens with no answer.
- Long answers timed out: lm-eval's chat requests were not streamed (client receives nothing until the full answer is
  generated), and its default 300s read timeout (with retries) ended long reasoning answers after about 15 minutes.
- Some AIME answers were empty due to the token budget: they came from answers still thinking at 15,000 tokens,
  in the original BF16 model as well - some of the checkpoints need more tokens than others to finish their answer. Furthermore, lm-eval did not include the server's "finish_reason" in the returned JSON, which made identifying this harder.
- The harness's environment file overrode the server address and model name given on the command line.

All of these are minor details, which, if not captured early can render a comparison between models/recipes unreliable. Therefore, before proceeding:

- AIME moved to `/v1/chat/completions` with vLLM's `qwen3` reasoning parser, which separates the thinking from the
  answer, the `"\nProblem:"` stop string was removed, and the client got an increased, explicit timeout and no retries.
- The environment file no longer overrides command-line values.
- Since some recipes specified an FP8 KV cache, while the BF16 model ran with a BF16 KV cache, a quantized model's performance confounded two effects: weight/activation quantization and its KV-cache precision. Therefore, KV cache quantization was deferred to after a recipe has been fixed.
- The running environment was pinned down: vLLM image and package versions required.

---

## Stage 1. Lock down the evaluation procedure and ensure reliability and reproducibility.

*Code: [stages/01_evaluation](../stages/01_evaluation/README.md)*

Having fixed the evaluation environment and task settings, the next question to address is how to distinguish actual performance difference from run-to-run noise of the original unquantized model, which may be present, e.g. due to the inference engine, even if generation settings are such that the model should produce deterministic output. This is critical as it allows us to specify a rule (a quality gate) that a model needs to pass to be considered of equivalent quality to Qwen 3.8 in BF16.

First, *every model was re-run under identical settings:* BF16 KV cache for all, 1,800s timeout, same concurrency settings. Second, the original BF16 model was run twice, under those settings, to measure the evaluation's own noise. To then quantify the difference in task accuracy between two models (one quantized candidate vs the unquantized Qwen) we can apply a statistical test for contingency (co-occurrence) tables. Assume that, for each task, b is the number of data points that only Qwen BF16 got right while the quantized model (QM) wrong, and c is the number of data points that the reverse is true (only QM was right on those items). The following 2 x 2 table can be formed for one task's N items:

| | QM right | QM wrong | Total |
|---|---|---|---|
| **BF16 right** | a | b | a + b |
| **BF16 wrong** | c | d | c + d |
| **Total** | a + c | b + d | N |

Note that the difference in task accuracy is Δ = (a + c) / N - (a + b) / N = (c − b) / N. In such cases of paired data, a statistical hypothesis test can be applied (McNemar, 1947) to determine whether the row and column marginal frequencies are equal: under the null hypothesis, H₀, the two models are equally accurate (an item is as likely to fall in b as in c), i.e. under H₀ each of the n = b + c discordant items can go either way with probability 0.5, independently. Therefore, b, conditional on n, follows a Binomial(n, 0.5) distribution. For large n the binomial is close to a normal distribution, so (b − c)² / (b + c) approximately follows a chi-squared distribution with one degree of freedom (adequate from about b + c ≥ 25). In this analysis, the exact test was employed with a correction (Holm, 1979) since, per model, the test had to be applied sequentially for each of the evaluation tasks. Furthermore, the standard error of the paired difference can be computed as se = √(b + c − (b − c)² / N) / N, and the 90% Wald interval is Δ +/- 1.645 · se.

This framework is useful as it allows detecting whether a model differs (McNemar's test), and then specifying a rule that decides if a quantized model differs more than an acceptable threshold from the BF16 version. The specified rule (quality gate) then becomes:

  - if |Δ| + 1.645 · se >= 1 pp (items scored pooled across all evaluation tasks), then the quantized model is not equivalent
    in quality to the unquantized BF16
  - for each task, if Δ - 1.645 · se <= -3 pp, then the quantized model is not equivalent in quality to the unquantized BF16

This paired analysis revealed that BF16 disagrees with itself run-to-run (e.g. due to vLLM's batching mechanism) on 160 of 4,165 evaluation task items (so any comparison with another model needs to reflect that variation in BF16), while none of the identified quantization recipes pass the quality gate.

### How precise one run is and having multiple runs per model.

The half-width of the pooled interval, 1.645 · se, is set by how many items the two models disagree on: ideally with Δ = 0 (perfectly lossless quantized model) it is 1.645 · √(b + c) / N. However, one run of a quantized model disagrees with BF16 on about 230-320 of the 4,165 items, which gives a half-width of about +/- 0.6-0.7 pp (+/- 0.67 pp at a typical 290 items difference). Therefore, a difference smaller than about 0.67 pp cannot be told apart from zero with one run a side, and, since the whole interval must stay within +/- 1 pp, a model passes only if its measured loss is below about 1 - 0.67 = 0.33 pp - which even BF16 against its own rerun does not meet (160 disagreements, about +/- 0.50 pp of run-to-run noise).

However, many of the evaluation item disagreements between models are not real differences between the models but items whose outcome changes from run-to-run. Running each model several times can smooth out some of this run-to-run noise. Each item is then scored by the share of runs in which the model (BF16 or quantized candidate) got it right: with four runs 0, 0.25, 0.5, 0.75 or 1 (an item right in three of the four runs scores 0.75). For each item the difference x = model's score - BF16's score lies between -1 and +1, Δ is the mean of x over the items, which equals the model's average accuracy over its runs minus BF16's, and the interval is Δ +/- 1.645 · sd(x) / √N. With one run a side x is -1, 0 or +1 and this is the interval of the paragraph above. With four runs, which was adopted, an unstable item counts as a fraction instead of a full win or loss, so the interval narrows.

![Figure T1](figures/figT1_gate.png)

*Figure T1.* The two conditions of the gate, on five examples: BF16 against its own rerun (its run-to-run noise), two
existing checkpoints (RedHat's NVFP4/FP8 mix and gittensor's NVFP4, one run each), B\* (the best all-NVFP4 recipe)
and B\*\*-20PB (mixed NVFP4/FP8, the final recipe), each with four runs against BF16's four. Each line is a model's accuracy difference from BF16 with its 90% interval: each item is scored 0/1 (in case of 1 run), or by the mean of a model's runs (in case of 4), and the interval is paired over items. Pooled over the four tasks: only BF16 against itself and B\*\*-20PB lie inside the shaded +/-1 pp. Per task: the RedHat mix reaches below -3 pp on MMMU, gittensor on MMMU and OCRBench, so they fail the individual-task rule: a model passes only if both conditions hold, and only B\*\*-20PB (and BF16 against itself, as it must) achieves that.

*Note that this procedure is systematic and rigorous, yet expensive computationally if one were to test multiple recipe candidates so in later sections a proxy will be proposed.*

**For a new model.**

To apply this part of the pipeline when quantizing a new model:

- Run original BF16 at least twice under the exact settings that will be used for candidate recipes, and derive the margins from that run-to-run noise.
- Test equivalence pooled, with a per-task quality floor.
- Remove anything that re-generates answers (e.g. timeouts with retries) and use the same KV-cache dtype for every model.

---

## Stage 2. Calibration data for quantization algorithms that require them

*Code: [stages/02_calibration_data](../stages/02_calibration_data/README.md)*

Many quantization algorithms require the range of the activations of the model to be quantized to determine their scaling factor at different levels (tensor, group, channel etc). Often, such calibration datasets are constructed from high-quality supervised fine-tuning data. In the current work, access to these data was not possible, thus a calibration dataset had to be constructed, ideally reflecting production use cases. Part of this calibration dataset will be used by the quantization algorithms to determine activation scales, and part for the evaluation of the model at different stages of the pipeline (scoring). Note that the latter must be distinct from the evaluation benchmark tasks to ensure fair scoring. Consequently:

1. Nine strata were defined, reflecting expected production as well as general use cases for a VLM: the application's own prompts, chat,
   reasoning/maths/code, long context, documents, photos, charts and maths in images, multilingual, tool calling.
2. The `application` stratum holds prompts of the application the model will serve, and it weighs the most. Ours are private:
   use your own here (see [examples/application](../examples/application/README.md)).
3. Compliant data collection: datasets were selected under a licence policy (commercial use required; non-commercial and share-alike data excluded).
4. Using the data points' prompts and images, the datasets' actual target responses were discarded and every response was instead generated with
   Qwen3.8-27B BF16 (the target model) with thinking on and greedy decoding. The model must be calibrated and scored on
   its own output and activation ranges.
5. Split the calibration dataset: 544 calibration sequences (3.2M tokens, 208 images) and 288 scoring sequences (1.68M
   tokens, 104 images), plus an output-length set. The output-length set measures how long expected production answers are. It contains several hundred application requests, each answered by Qwen3.8-27B BF16 greedily with thinking on and the remaining of the 32,768-token context as budget, so it stops on its own. For the short prompt, the median output length (thinking and answer) is 526 and the 90th-percentile length is 2,910 tokens, while for the long prompt 806 and 2,852 respectively. The output-length set is used for the latency cost model (a request's time = prefill + output length × decode step, see later on Stage 6), the precision/latency allocation budgets (see Stage 8) and the fixed-length benchmark, whose outputs use these lengths so that every model does the same work. It is kept distinct from the calibration and scoring sets so that the medians and 90th percentiles rest on many prompts that the recipe never encountered.

The following table summarizes the calibration dataset and the assumed production weights per stratum:

| Stratum |	Content |	Weight |
| --- | --- | --- |
|`application`	|The application's own prompts | 0.40|
|`chat`	|Chat | 0.10|
|`reasoning`	|Math, code and reasoning	|0.10|
|`long_context`	|Long-context question answering over 8–32K-token book chunks |0.10|
|`documents`	|Document images: DocLayNet pages, CoSyn charts and tables |0.08|
|`photos`	|Photo description and questions |0.04|
|`visual_reasoning`	|Images that need reasoning: geometry, chart arithmetic, counting, spatial relations	|0.08|
|`multilingual`	|Multilingual chat |0.05 |
|`tools`	|Tool calling |0.05 |
|Sum	|	|1.00 |

**For a new model.**

To apply this part of the pipeline when quantizing a new model:

- Weight the data by the expected production traffic, and include images if production has them.
- Generate the responses with the unquantized model you are quantizing.
- Count a prefix shared by many samples once so that its token count does not dominate the statistics.

---

## Stage 3. Fast assessment of candidate recipes: token distribution difference to BF16, and exact fake quantization

*Code: [stages/03_kl_proxy](../stages/03_kl_proxy/README.md)*

So far, Stage 0 gave the fixed evaluation environment, Stage 1 determined a systematic method to detect model quality drop, and Stage 2 produced calibration data to use with quantization algorithms that require them. As mentioned in Stage 2, producing a full quantized model checkpoint given a recipe and evaluating on a set of benchmark tasks is time- and compute- intensive. In this stage, a proxy is constructed that allows comparing candidate recipes faster. This proxy is a quantification of the difference of output token distributions (via the Kullback-Leibler divergence, henceforth KL) at each generation position between the candidate quantized model and the unquantized BF16.

To begin with, reference output token distributions are extracted using Qwen3.8-27B and the scoring part of the calibration dataset. A forward pass of the model is run over the 288 scoring sequences (prompt + BF16's own response), and the top 128 next-token probabilities at every response position are stored - this amounts to 478,604 positions and 470 MB and they are obtained in less than 10 minutes. Next, to benchmark a candidate quantization recipe, the following steps are taken:

1. **Compute the KL per position.** A candidate quantized model reads the same tokens (prompt + BF16's own response - teacher forcing). At each generation position the KL(BF16 ‖ candidate model) is computed over BF16's top-128 tokens (more specifically, of those that are also in the candidate model's output distribution) plus one bucket for the rest of the tokens. Merging tokens can only lower the KL, so this is a lower bound, yet it is fairly tight because the top 128 hold almost all the probability mass.
2. **Build a fake quantization (`fq`) library.** Fully building and storing a quantized model takes time and space (e.g. 20-80 minutes, about 20 GB each) and doing that repeatedly hinders experimentation. Therefore, a library that quantizes any subset of model units (a unit is one quantized weight matrix as vLLM runs it, defined in Stage 6) on the fly inside the HuggingFace model is built, with quantized values identical to llm-compressor's, such that a quantization configuration is scored without building the actual checkpoint.

Given the fake quantization library, one needs to ensure that measurements using fake-quantized models will actually correspond to the same measurements were the models actual quantized checkpoints served via vLLM. Therefore, the following measurements need to be done first:

3. **Incorporate the noise floor.** The KL between two BF16 runs using HuggingFace (HF) PyTorch code that differ only in batching and padding is measured, where each calibration stratum enters the total measurement (which is calculated at 4.84e-4, the smallest difference this method can resolve) weighted by its assumed production share. Then every KL is reported in units of this floor, for instance, "92 floors" means 92 times this numerical noise.
4. **Incorporate the effect of the serving engine.** Because the serving engine uses different compute kernels from HF's implementation and thus some measurement noise might enter, BF16 served by vLLM is compared against the HF reference: 1.3 floors, about 1% of the KL difference between BF16 and a fully quantized model, which was measured to be 60-100 floors above BF16.

What the above allows us to do is a quick screen of a recipe in 10-20 minutes, resolving differences of about 1% of the quantization error (one noise floor out of the 60-100 floors a fully quantized model usually is at). We can now quickly quantize part (e.g. 1 or a few targeted layers) of the model and evaluate the impact this has on the output.

![KL tails per stratum](figures/figT_kl_tails.png)

*KL per position, by stratum (measured).* The share of response positions whose KL exceeds a value, in noise floors, for the final recipe (B\*\*-20PB), the all-NVFP4 B\*\* and BF16 itself served by vLLM (grey). Each point is one response position; the vertical line at 1 is the noise floor. KL(BF16 ‖ model) is the per-step (along the scored text) divergence from BF16's next-token distribution (HF, top 128 plus a rest bucket: a lower bound). The noise floor is the KL of BF16 against itself when only batching and padding change. B\* = B-RTN-46 (NVFP4 W4A4, round-to-nearest with Four Over Six scales). B\*\* = B\* with an NVFP4
`lm_head`. B\*\*-20PB = B\*\* with its most cost-effective units upgraded to FP8 within a budget (PB) of 20% of B\*\*'s end-to-end latency (details at later stages). What this figure shows is that:

1. Quantization has a real impact on model output: in every stratum the quantized curves are to the right of BF16's (grey): about
   60% of positions are above one noise floor for the quantized models against about 30% for BF16, and about 20% of positions (B\*\*-20PB; 28% for B\*\*) are above 100 floors against 0.02% for BF16.
2. A very small percentage of positions diverge greatly: less than 1% of positions (B\*\*-20PB; less than 2.5% for B\*\*, depending on the stratum) are above
   1,000 floors, none for BF16, and the tails reach 10,000 floors at a few positions.

**For a new model.**

- Score along BF16's own text, on response positions only, against a noise floor that has been measured.
- Make fake quantization exactly match the tool that will build the real checkpoint and verify that.

---

## Stage 4. Recipe framework and model components most impacted by quantization

*Code: [stages/04_diagnosis](../stages/04_diagnosis/README.md)*

Now that we have a fast proxy to assess candidate recipes via fake quantization, we can easily investigate what impact quantization has on which model components. Specifically:

1. We study activation statistics to find the largest activation value at each of the 257 quantized input sites (i.e. inputs of linear layers), per stratum, which will determine the scale for that site.
2. Investigate what the quantization of GDN's gates `in_proj_b`/`in_proj_a` actually contributes. One of the existing recipes included this element as a significant contribution which should be verified. These gates are natively cheap (small 5,120 to 96 dimensions projection matrices) and it is not guaranteed that quantizing them is worth the trade-off between speed and accuracy.
3. Investigate which model block (MLP, attention, GDN, `lm_head`) is most sensitive to quantization.

Not surprisingly, this investigation revealed that including image and production data in the calibration is critical: the application stratum sets the activation scale at 83 sites, while the image strata at 115. Furthermore, the GDN gates are better off staying unquantized in BF16: in NVFP4 they add 1.6 floors of KL, but, importantly, decode time almost doubles (0.46 ms per step versus 0.22 ms). This is because for the given matrix size (tiny compared to other weight layers), at one token the fixed cost of quantizing activations and loading the corresponding kernels dominates. Finally, when each block type (across all layers) is quantized alone, none of them in particular seems to dominate the total KL (MLP incurs 42% of the KL, attention 25%, GDN 23%, `lm_head` 11%). Looking at the relative cost, namely, KL over the number of parameters ratio, attention is the most sensitive at 17.6 KL floors per billion parameters, against 2.9 for the MLP.

These findings allow setting a principled framework for the recipe that will be developed:

| Part of the model | Precision | Notes |
|---|---|---|
| Every linear layer of the 64 decoder layers (MLP, attention, GDN `in_proj_qkv`, `in_proj_z`, `out_proj`) | NVFP4 W4A4 (weights and activations both at 4-bit) | |
| GDN `in_proj_a` / `in_proj_b` (`in_proj_ba`) | BF16 | in NVFP4 it slows decode time |
| `lm_head` | BF16 (at this stage) | revisit once decoder recipe has been fixed |
| Embeddings, norms, vision encoder, GDN's conv and gates | BF16 | |
| KV cache | BF16 | revisit at serving once recipe has been fixed |
| Fused units (layers that share an input, e.g. GDN's `in_proj_qkv` + `in_proj_z`) | One shared global scale per unit | the serving kernel fuses them into one matrix - llm-compressor does not link `in_proj_qkv` and `in_proj_z` by itself, so a patch had to be applied and checked in every build |
| Calibration data | All nine strata (the application's shared prefix counted once) | Application and image activations set the quantization scales at 83 and 115 sites respectively (out of 257 in total)|

**For a new model.**

- Benchmark tiny projections separately: a 4-bit format can be slower than BF16 at decode.
- Run a block ablation to identify where higher precision must be attributed.
- For every fused projections group in the built checkpoint, check what the serving engine fuses.

---

## Stage 5. Refining the recipe and determining the task quality-latency trade-off

*Code: [stages/05_nvfp4_recipes](../stages/05_nvfp4_recipes/README.md)*

The main framework for building a recipe has now been fixed - the next step is to determine the specifics that will help achieve the best quality in the benchmark tasks with the smallest feasible impact on latency: how close to BF16 quality can the quantized model be with every unit in NVFP4 (the fastest configuration that natively utilizes Blackwell tensor cores), without slowing down inference?

To answer that question, the most popular quantization algorithms were explored in candidate recipes in a systematic way - four recipes in a 2 × 2 design and a refinement on top:

| | Round-to-nearest (RTN) | GPTQ |
|---|---|---|
| **No smoothing** | B-RTN | B-GPTQ |
| **Smoothing** | B-SMOOTH-RTN | B-SMOOTH-GPTQ |

- **RTN vs GPTQ:** determines how weights are rounded. RTN rounds each weight to the nearest level while with GPTQ (Frantar et al., 2022) weights are rounded one at a time, and the weights not yet rounded are adjusted to compensate the error each rounding introduces. Activation scales come from the calibration maxima.
- **Smoothing vs no smoothing**: a few input channels of a layer may have very large activations (outliers), which would force a coarse 4-bit scale on all the others. The SmoothQuant (Xiao et al., 2022) approach divides each input channel's activations by a factor s_j = max|X_j|^α / max|W_j|^(1−α), and multiplies the corresponding weight column by the same factor. As a result, the layer's output is unchanged, but part of the outliers moves into the weights, whose quantization can manage that better. The required division is incorporated into the preceding RMSNorm (normalization layer) or projection. How much of the activation outlier is moved into the weight is specified by a parameter α (0 to 1). The standard SmoothQuant uses one α for the whole model, while AWQ (Lin et al., 2023) specifies an α per layer according to output error. A finer-grained approach based on a grid-search was implemented, where α is searched separately at each of the 192 (64 decoder layers x 3) candidate smoothing points (three per layer, namely the token mixer's input, i.e. full attention or GDN, the MLP's input and down_proj's input), keeping the value with the smallest W4A4 output error of that layer. In addition, a `leave unsmoothed` option was also allowed, since even α = 0 still rescales the channels, so a candidate point is smoothed only where smoothing lowers its error.
- **B-RTN-46:** Four Over Six weight scales (Cook et al., 2026): per block of 16, scale the maximum to 6 or to 4, whichever loses less - this is the refinement step, applied on the best of the previous four competing recipes (round-to-nearest without smoothing, see below).

![Figure T2](figures/figT2_nvfp4.png)

*Figure T2 (schematic).* How NVFP4 stores a block of 16 values: one shared scale, and each value rounded to one of 15 levels. The standard scale (top) maps the block's largest value to 6, while Four Over Six also tries mapping it to 4 (bottom), where the grid's higher end is finer - whichever gives the smaller squared error is kept.

Each recipe was screened by the fast proxy (Stage 3, KL), then run on all tasks, with latency measured on the production prompts of the calibration scoring data:

| Recipe | KL (floors) | Pooled Δ vs BF16, one run (pp) |
|---|---|---|
| B-RTN | 99 | −0.79 |
| B-GPTQ | 69 | −1.06 |
| B-SMOOTH-RTN | 76 | −1.01 |
| B-SMOOTH-GPTQ | 59 | −1.15 |
| B-RTN-46 = B\* | 92 | −0.55 |

The four recipes were tied within noise (with B-RTN closest to BF16 in terms of task accuracy), so the refinement was applied on the simplest (RTN) and fastest to apply - GPTQ would need additional effort to hold each block's 4-or-6 choice during its weight updates. Eventually, the conclusions of this stage were:

- Speed: 13.4 ms per output token against BF16's 34.3 ms.
- KL drop did not match accuracy: GPTQ and smoothing reduced KL by 31-40%, yet at no accuracy gain. To set a ceiling to that, Qwen's all-FP8 checkpoint was tested and found to have 11x less KL than B\*, running 40% slower, and scoring the same (-0.77 pp, one run) on the four benchmark tasks.

However, even the determined best recipe (B-RTN-46 = B\*), did not meet the quality gate set earlier: with four runs each of BF16 and B\*, B\* loses 0.82 pp [0.37, 1.26] and fails the quality bar. What needs to be investigated next is to spend some latency to meet the quality gate, namely upgrade some units to FP8 in a mixed-precision NVFP4/FP8 recipe.

**For a new model.**

- Try round-to-nearest first; it is fast to build and often as good as more sophisticated, more expensive algorithms.
- KL is a fast screening proxy - accuracy still needs to be measured on the benchmark tasks for a decision.
- Decide how many runs each side gets before the results are read and use the mean of runs.

---

## Stage 6. Refining the recipe: mixed-precision and its cost

*Code: [stages/06_latency_model](../stages/06_latency_model/README.md)*

A refined recipe has now been determined and found that it does not meet the quality threshold. Before working on a mixed-precision recipe, first we ensure that the serving engine effectively supports one.

Although an existing mixed-precision recipe had already been served with vLLM (RedHat, FP8 per channel in attention, GDN's projections and the MLPs of layers 56-63, NVFP4 in the other MLPs), the following items still needed verification:
  - Our recipes could be served too by vLLM, namely the model components as listed in the recipe are put in the right group by their name, while the BF16 vision encoder is left unquantized.
  - FP8 per 128 × 128 block is supported - only tried when testing Qwen's all-FP8 checkpoint, which uses a different checkpoint format and another code path in vLLM.
  - The kernels that vLLM selects for a mixed-precision recipe had to be identified to measure their performance.
These are checks that cost minutes and can save hours of experimentation if not overlooked. To apply them, two full-size checkpoints were built from B-RTN with the units of decoder layers 0-1 in FP8, one per FP8 variant. Each was served with a text and an image request, and the kernels vLLM picked were extracted from its log. Both checkpoints loaded and answered the text and image requests correctly, while each format ran on its own native kernel: NVFP4 on FlashInfer's CUTLASS NVFP4 kernel, FP8 on CUTLASS's FP8 kernels.

Having the confidence that a mixed-precision recipe as we plan to investigate it can be served by the inference engine, we need to specify a systematic way to quantify the latency cost that a higher (FP8) precision unit would induce. In the following, `unit` is one of B\*'s 256 quantized linear layers as vLLM runs them, i.e. layers that vLLM fuses into one matrix (attention's q/k/v, the MLP's gate/up, GDN's `in_proj_qkv` + `in_proj_z`) form one unit, because a fused matrix has one format. Each of the 64 decoder layers (the model's transformer blocks, numbered 0-63) has four units: attention's `qkv_proj` and `o_proj` in the 16 full-attention layers, or GDN's `in_proj_qkvz` and `out_proj` in the 48 GDN layers, plus the MLP's `gate_up_proj` and `down_proj`. The `lm_head` and GDN's `in_proj_ba` (BF16, Stage 4) are not units. Each unit is kept at NVFP4 or upgraded to FP8.

The next question that comes up is how long each unit takes in each format (NVFP4, FP8). To produce a ranking of the units from the most to least worthy of upgrading (see below Stage 7), a metric for quality loss versus latency increase needs to be proposed. However, as with potential recipes earlier, measuring this effect end to end, one unit at a time, is impractical. It would take 256 checkpoints, each built, served and benchmarked, and each would have to show a very small difference. An average production request takes B\* 10.1 s, and upgrading one unit adds 6.5 ms (an attention o_proj or GDN out_proj, the smallest unit) to 38.5 ms (an MLP gate_up_proj, the largest), 0.06-0.4% of the request. Instead, the cost is built from parts. A unit's time depends only on its shape, its format and the number of tokens it processes, and the 256 units have just five shapes (5,120 × 6,144, 14,336 × 5,120, 16,384 × 5,120, 5,120 × 17,408, 34,816 × 5,120). So vLLM's linear layer was timed on its own, for each of the five shapes in NVFP4 and in FP8, at the token counts a request uses: one token per decode step, and prefill chunks of up to 8,192 tokens. Each call ran in a CUDA graph, after the same FlashInfer autotuning the server runs at startup, and cycled through 16 copies of the layer so that the weights come from memory, not from the L2 cache. At this level the difference is large and reproducible (FP8 takes 1.5-2.1× NVFP4's time). The request model (see below) then turns these layer times into seconds per request: a unit's cost is its FP8 - NVFP4 difference per prefill chunk times the prompt's chunks, plus its difference per decode step times the output length.

What the analysis showed is that FP8's extra time depends on how many tokens a call carries: at one token (decode), a unit in FP8 takes 1.5-1.8× its NVFP4 time. Such a call mostly reads the weights, and FP8 weights are about 1.8× the bytes. Per decode step, the 256 units take 9.7 ms in NVFP4, 16.5 ms in FP8 and 30.6 ms in BF16. At an 8,192-token prefill chunk, FP8 takes about 2.1× NVFP4's time: the call is compute-bound, and the tensor cores run FP4 at twice FP8's rate.

**The latency cost model per production request.**

The following model was then proposed to measure latency per request on the production-like stratum of the calibration scoring set. The time T per request comprises running every unit once per prefill chunk and once per output token. Therefore:
  ```
  T = Σ_c t(m_c) + L × t(1)

  Δt(u) = Σ_c [ t_FP8(u, m_c) − t_NVFP4(u, m_c) ]  +  L × [ t_FP8(u, 1) − t_NVFP4(u, 1) ]
          └──────── prefill: one call per chunk ────┘     └──── decode: one call per output token ────┘

  Δt̄(u) = 0.5 × Δt_short(u) + 0.5 × Δt_long(u)
  ```

  where:
  - **t_f(u, m)** is the time of one call of unit u in format f (FP8 or NVFP4) on m tokens, measured as in the previous paragraph. Sizes between the measured ones are interpolated on a log-log scale.
  - **c** runs over the prompt's prefill chunks. A prompt of P tokens is split into ⌈P / 8,192⌉ chunks. Every
    chunk has m_c = 8,192 tokens except the last, which holds the remainder. The short prompt (P ≈ 8,400) gives chunks of
    8,192 + 208 tokens, and the long one (P ≈ 22,000) gives 8,192 + 8,192 + 5,616.
  - **L** is the output length, i.e. the number of decode steps. The median is 526 tokens for the short prompt and
    806 for the long one (Stage 2's output-length set).
  - **Δt_short(u), Δt_long(u)** are Δt(u) for each prompt.
  - **Δt̄(u)**, the average of Δt_short(u), Δt_long(u) with equal traffic shares, is the unit's price.

  For example, one MLP `gate_up_proj`: at one token FP8 adds 50.2 µs, so decode adds 50.2 µs × 526 = 26.4 ms (short) and
  50.2 µs × 806 = 40.5 ms (long), an average of 33.4 ms. Prefill adds about 5.1 ms on average, for a total of 38.5 ms. The model was verified against measured latency before using it.

Applying the proposed model showed that keeping every unit in FP8 adds 5.25 s per request at the production median, about half of B\*'s 10.1 s - 87% of it is decode: a request runs 2-3 prefill chunks but 526-806 decode steps. Furthermore, FP8 per 128 × 128 block costs 2.8% less than per-channel - a number that allows us to factor in quality impact. We can consider selecting this quantization variant based on the quality proxy (KL, on 10 units): per block removed more KL in 7 of 10, so every FP8 unit from here on is per-block quantized. Finally, an NVFP4 `lm_head` saves 0.6-0.8 s per request (1.58 ms per decode step in BF16, 0.44 ms in NVFP4) - this will be revisited in Stage 8.

| Shape (N × K) | Units | Kinds | ms added per request, per unit |
|---|---|---|---|
| 5,120 × 6,144 | 64 | attention `o_proj`, GDN `out_proj` | 6.5 |
| 14,336 × 5,120 | 16 | attention `qkv_proj` | 15.6 |
| 16,384 × 5,120 | 48 | GDN `in_proj_qkvz` | 18.0 |
| 5,120 × 17,408 | 64 | MLP `down_proj` | 19.7 |
| 34,816 × 5,120 | 64 | MLP `gate_up_proj` | 38.5 |

**For a new model.**

- Time the serving engine's own layers, with the same autotuning and graphs as production.
- Validate the cost model on two real checkpoints.
- Use latency, not bits or model size, as the cost: the same parameter count costs very different time in prefill and
  decode.

---

## Stage 7. Mixed-precision's quality-latency trade-off

*Code: [stages/07_upgrade_database](../stages/07_upgrade_database/README.md)*

Now that a mechanism is in place for assigning a price for every unit, the value of every unit can be assessed next, individually first, and as an ensemble later. Given the metrics obtained from the previous cost model, units can be ranked by value per cost. However, task accuracy cannot measure the value as one unit is about 1/256 of the error, a granularity that benchmarks cannot resolve (about +/- 0.5-0.7 pp per run, see Stage 1), while the fast and cheap proxy (KL) can resolve about 1% of the error (Stage 3).

To measure each unit's value, B\* was emulated in the BF16 model using the fake-quantization library (`fq`, Stage 3) - fq basically puts B\*'s quantized values into BF16 tensors so the unchanged BF16 model computes what B\* computes, and any unit's format can be swapped cheaply: B\*'s NVFP4 values (the same FP4 numbers and scales as in B\*'s checkpoint) are decoded to BF16 weights, and the activations are rounded to NVFP4 with B\*'s own scales. The ordinary BF16 model can then compute with them, and switching a unit to another format requires replacing one tensor. The emulation differs from vLLM in the following two ways. Decoding to BF16 rounds each value by up to 0.2%, and vLLM's FP4 kernels do their arithmetic in a different order. Emulated B\* scores within the engine gap of B\* through vLLM on the full scoring split. Then, iterating over the 256 units, each one was quantized to FP8 from its BF16 weights while every other unit kept its NVFP4 value, the model's output was scored against the BF16 reference, and the unit was switched back. Sensitivity is thus measured inside the quantized model, at its output. At the end of this procedure, the result is an upgrade database with one row per unit containing:
- its gain, ΔKL = KL(B\*) − KL(B\* with only this unit in FP8 per block), overall and per stratum, in noise floors and as a share of B\*'s KL;
- the KL, 99th percentile and flip rate per stratum with the unit upgraded;
- each sequence's mean KL, for paired bootstrap intervals.
Scoring 256 separate configurations would take about 52 GPU-hours (12.1 minutes per full pass). Three things reduce this time to 9.9 hours. First, B\* stays loaded, and upgrading a unit means replacing one tensor. Second, a unit in decoder layer L cannot change anything before layer L, so B\*'s own pass saved the hidden states entering decoder layers 0, 8, 16, 24, 32, 40, 48 and 56 (for space reasons, 46 GB, in CPU memory versus 380 GB if all layers were saved), and each unit's pass starts from the nearest saved layer at or below its own: on average about half of the model needs to run every time. Third, a stratified third of the scoring set is used, which is enough to resolve one unit's gain. Together: about 2.3 minutes per unit. Each unit in FP8 removes a median 1.3 floors of B\*'s 90.2. Finally, an additivity check upgraded 20 random sets of 5-40 units together and compared each set's measured gain with the sum of its units' single gains. The ranking is preserved but the total gain does not: sets with larger summed gains removed more KL, so the single gains can rank units but the database cannot predict an allocation's KL.

**For a new model.**

- Measure sensitivity in the quantized model, at the output, one unit at a time.
- Cache hidden states at a few layers so each unit's pass starts close to it.
- Test additivity on random sets before using summed predictions.

---

## Stage 8. Allocate FP8 precision, measure, and select units to upgrade

*Code: [stages/08_allocation](../stages/08_allocation/README.md)*

Given the upgrade database (Stage 7), the latency cost model (Stage 6) and the decision rule (Stage 1), we can systematically allocate FP8 to units until we achieve the necessary quality - that configuration will also be the fastest. To begin with, units are sorted by KL removed per millisecond, and four latency-increase budgets are filled from the top of that list: +2%, +5%, +10% and +20% of B\*\*'s latency (27, 50, 80 and 129 units respectively). The cheapest allocation that reliably passed the quality gate is B\*\*-20PB, for which we then tested keeping the `lm_head` at NVFP4 or FP8. A summary table follows below:

| Model | KL (floors) | Time vs B\* | Pooled Δ vs BF16, four runs (pp) | Gate |
|---|---|---|---|---|
| B\* | 92 | 0 | −0.82 [−1.26, −0.37] | fails |
| B\*\*-10PB | 77 | +3.7% | −0.67 [−1.11, −0.22] | fails |
| **B\*\*-20PB** | **58** | **+12.8%** | **−0.43 [−0.88, +0.02]** | **passes** |
| B\*\*-20PB, FP8 `lm_head` | 48 | +15% | −0.80 [−1.23, −0.38] | fails |

The `lm_head`: NVFP4 instead of BF16 adds 12-13 floors of KL but saves 7.5% of B\*'s time. At equal cost, that time buys more KL back when spent on FP8 units, so the `lm_head` went to NVFP4: B\*\*.

Eventually, B\*\*-20PB is the proposed recipe: 129 of 256 units in FP8, 65.6% of the parameters in NVFP4, 22.6 GB against BF16's 55.6 GB.

![Figure 1](figures/fig1_scorecard.png)

*Figure 1.* Every model and recipe evaluated, one row each: KL through vLLM in noise floors,
pooled accuracy against BF16's four runs with the +/- 1 pp margin shaded, end-to-end time on the production prompts against BF16's, and the gate's verdict (P passes; F fails, with what fails). Only B\*\*-20PB passes. ¹ Pooled over the four decision tasks: MMMU (900 items), MMStar (1,500), OCRBench (1,000) and RealWorldQA (765); a model with several runs is scored by their mean. ² 32 application prompts, greedy, prefix caching on. The width of the latency intervals comes from the output length (each model's greedy answer to a prompt is longer or shorter than BF16's), not from timing. ³ The names are explained at the top of this page.

![Figure 3](figures/fig3_pareto.png)

*Figure 3.* A Pareto-like plot for the recipes. KL against speed, relative to BF16; left at equal token counts, right on the production prompts. B\*\* and its budgets form a line: each budget buys KL with latency, with diminishing returns. ¹ As in Figure 1. ² The gate of Stage 1. ³ Random-token prompts of the two application lengths (about 8K and 22K tokens) with 526 and 806 output tokens, greedy, one request at a time, no prefix reuse, so every model does the same work. ⁴ The same 32 prompts as in Figure 1: the ratio of the model's end-to-end time to BF16's, per prompt, with the median and its 95% bootstrap interval. ⁵ The traffic-weighted mean KL over the response positions, through vLLM, in noise floors (Stage 3). ⁶ The fill gets darker with the budget.

**For a new model.**

- Fill several budgets from the ranked list and measure them all.
- Let the pre-agreed rule pick, and test obvious candidates the ranking left out (like the `lm_head` in our case).

---

## Stage 9. Build reproducibly and validate the recipe

*Code: [stages/09_build](../stages/09_build/README.md)*

The final goal of the work is to produce the discovered recipe (Release Candidate 1/RC1 = B\*\*-20PB) that can be built and deployed via a single script. As such, a minimal package is built that:

1. contains [`apply_recipe.py`](../stages/09_build/apply_recipe.py):
      i.   calibrate (one BF16 pass over the 544 sequences, recording the largest input at each NVFP4 unit),
      ii.  quantize every relevant unit from the BF16 weights and copy every other tensor bit for bit,
      iii. write the compressed-tensors config vLLM reads,
      iv.  check everything.
2. validates KL through vLLM, accuracy (reusing B\*\*-20PB's four runs, since the tensors are identical),
   latency in three sessions with identical flags, MTP.
3. contains the scripts that build the calibration data, the datasets' licences ([NOTICE.md](../NOTICE.md)) and a pinned [Dockerfile](../docker/Dockerfile).

---

Stages 0-9 cover the discovery, benchmarking and reproducibility of the recipe that is proposed for the production case. The next steps cover serving tuning and benchmarking under single and concurrent requests, and realistic production scenarios.

## Stage 10. Tuning for a single request

*Code: [stages/10_single_request](../stages/10_single_request/README.md)*

In this context, the following aspects will be investigated within the serving engine: caching, speculative decoding, and specific kernels, for example attention kernels. The investigation will focus again on a build-up system: first, given the fixed recipe, optimize serving a single request - afterwards, optimize serving multiple concurrent requests.

To ensure reproducibility and that any observed effects could be safely attributed to serving settings, the vLLM server is started five times with the same settings, using the same calibration dataset prompts (the application stratum, 32 prompts in total) and greedy decoding. The latter is necessary so that any output differences would not come from sampling but rather from numerics, e.g. kernels used, compilation. Furthermore, the use of prefix caching and chunking were investigated, by sending each prompt twice per server start (with and without prefix caching) and trying different chunking sizes (chunks of 8,192, 16,384 and 24,576 tokens). Speculative decoding was employed as well, where the model's built-in MTP layer drafted 1-5 tokens per step, and then two additional external drafting models (DSpark and DFlash 2, 7 draft tokens) were tried. Finally, three attention backends were measured. The attention backend is the kernel vLLM uses for the model's 16 full-attention layers, and it runs in every forward pass (prefill, single-token decode, verification step during speculative decoding). When it comes to inference optimization, one has to decide, first, what decoding step the server will actually run (single-token, speculative drafting). Then, if speculation is selected, the verification step should be profiled and the attention backend chosen for it, as a backend that is fast for single-token decode can be slow for multi-token verification. Note, also, that since the backend changes the numerics, its accuracy has to be screened again.

In our case, profiling MTP showed attention growing sharply in the verification step of the speculation. Under vLLM's default backend (FlashAttention 2), attention took 4-8% of a single-token decode step. When the model verifies 5 tokens per step, attention rose to 24% of the step at an 8K context and 45% at 22K. This is because FlashAttention 2 splits a long KV cache across the GPU when each sequence has one query token, but not when it has several. Consequently, one request's verification runs on only a few of the GPU's streaming multiprocessors, 7× slower at 8K and 10× at 22K. Given this, three backends were compared: FlashAttention 2, FlashInfer and Triton. Each ran with speculation off and on (with MTP at 4 draft tokens), on fixed-length 8K and 22K prompts. Without speculation, i.e. one token per step, all three took about 14.8 ms - with speculation (MTP) the step (4 tokens) took 23.4/30.6 ms (8K/22K) with FlashAttention 2, 19.7/20.4 ms with FlashInfer and 26.0/36.1 ms with Triton. FlashInfer's step does not grow a lot with context because it keeps splitting the KV cache. Based on these measurements, FlashInfer was adopted: on the production prompts the time per output token fell from 0.47× to 0.40× of decoding without speculation. The accuracy screen passed (+0.09 pp against RC1, -0.34 pp against BF16).

![Figure T3](figures/figT3_speculation.png)

*Figure T3 (example schematic, measured step times).* Without speculation every step of the full model produces one
token. With MTP, a small draft layer (coming with Qwen 3.8) proposes 4 tokens and one pass of the full model checks all of them at once. The
step keeps the drafts up to the first wrong one, plus one token of the model's own. A step costs more (about 20 ms
instead of 14.8) but produces 3.2 tokens on average. The step times and the 3.2 tokens per step are measured
(production prompts, greedy); the sequence of accepted drafts shown is an example for illustration.

Regarding reproducibility, we found that in compiled mode, the server start effects are not reproducible when it comes to the output. To find out why outputs differ across server starts, we repeated requests within one start (found identical), ruled out the autotuning caches, hash seed and Inductor options, and compared execution modes: eager mode was bit-identical across starts, while compiled mode was not, with or without CUDA graphs. So the cause seems to be the torch.compile path, probably last-bit differences amplified by RC1's FP4 activation quantization (not further investigated, so this is assumed). Output-identity checks would therefore need to run in eager mode. The time per output token is stable (14.78-14.79 ms), while end-to-end time varies with output length (8.8-11.8 s). Therefore, settings are compared by time to first token (TTFT), time per output token (TPOT) and a fixed-length benchmark, while exact output match is checked only within one start or in eager mode. Prefix caching reduced TTFT 4× since the prefix shared by every request (about 8K tokens, chat template included) is not recomputed, while prefill chunks stay at 8,192 - larger chunks do not shorten the TTFT and cost KV capacity. For speculative decoding we observed the following:

| One request, production prompts (greedy) | TTFT p50 (s) | TPOT p50 (ms) | TPOT vs TPOT without speculation, per prompt |
|---|---|---|---|
| Baseline: prefix caching, no speculation | 0.20 | 14.8 | 1 |
| + MTP, 4 drafts (FlashAttention 2) | 0.32 | 7.9 | 0.47 |
| + FlashInfer attention (adopted) | 0.33 | 6.3 | 0.40 [0.39, 0.42] |
| DSpark drafter, 7 drafts (FlashInfer) | 0.31 | 5.9 | 0.37 |
| DFlash 2 drafter, 7 drafts (FlashInfer) | 0.30 | 5.2 | 0.33 |

![Figure E7](figures/figE7_speculation.png)

*Figure E7.* More drafts help with diminishing returns: 4 drafts give 0.47×, 5 give 0.45×. FlashInfer is important for speculation because FlashAttention 2 does not split a long context's KV cache across the GPU when a step checks several tokens at once, so its verification step grows with the context. The external drafters are faster per token, but they hold about a third fewer requests in memory and need a third-party model. Therefore, MTP with 4 drafts was kept. TTFT rises from 0.20 to 0.32 s with MTP, because vLLM recomputes the last cached block of the prefix for the drafter. Grey bars use FlashAttention 2; *k* is the number of draft tokens, and "mode A" in the title means greedy decoding, one request at a time. The accuracy screen passes: one run on the four decision tasks with FlashInfer and MTP, +0.09 pp [-0.43, +0.61] against RC1's four runs and -0.34 pp [-0.92, +0.24] against BF16's four.

At this stage, at one request, RC1 decodes in 6.3 ms per token. However, speculative decoding keeps an extra state per request in memory, and production will send more than one request at a time: cache settings (Stage 11) and concurrency (Stage 12) will be explored next.

**For a new model.**

- Check whether outputs repeat across server starts before comparing outputs between settings. If not, compare
  per-token timings and distributions, not individual outputs.
- Keep prefix caching if production prompts share a prefix; check that it gives identical outputs.
- Try the model's own draft layer before external drafters; count the drafter's memory per request, not just its speed.
- Pick the attention backend for multi-token verification steps, not for single-token decode.

---

## Stage 11. KV-Cache and GDN state precision

*Code: [stages/11_cache_precision](../stages/11_cache_precision/README.md)*

We now turn our focus to KV cache precision (FP8) of the full-attention layers, and quantization of the GDN layers' recurrent state (BF16 instead of FP32) - what is the impact of these on accuracy and what do we gain? The impact of these is not meaningful under one request, but under concurrent load that changes: both set how much memory each request occupies, and so how many requests fit at once (see later Stage 12). Starting from the previous step's configuration, we:

1. set KV cache at FP8 (`--kv-cache-dtype fp8`, no calibrated scales) and GDN recurrent state at BF16 (`--mamba-ssm-cache-dtype bfloat16`);
2. measured KL through vLLM against the adopted configuration, paired position by position, by stratum and by position in long sequences;
3. measured accuracy on the four decision tasks: one run each, and three more for the BF16 state;
4. measured latency at one request, and the capacity that vLLM reports (see below Figure T4).

![Figure T4](figures/figT4_blocks.png)

*Figure T4.* **(a)** vLLM keeps every layer's cache in one pool of equal blocks and makes a block as large as one GDN layer's recurrent state (~3.3 MB in FP32). An attention block therefore holds as many tokens' KV as fit in that size: 816 in BF16, twice as many (1,616) in FP8, and half as many (432) when a BF16 state shrinks the block (to ~1.8 MB). **(b)** Each request in flight holds its own GDN state for all 48 layers, whatever its length. With prefix caching and MTP, vLLM keeps 2 + k copies of it: the running state, a checkpoint at the last block
boundary, and one per draft token, so 6 at 4 drafts. That is about 1 GB per request, more than the 0.9 GB of KV of a 12K-token prompt. An FP8 KV cache halves only the per-token part, while a BF16 state halves the fixed part, the larger one, so more requests fit. **(c)** Prefix caching keeps only whole blocks, and with MTP vLLM recomputes the last matched block to obtain the hidden states the draft layer needs: the draft layer predicts from the main model's output at the last prefix token, not from the KV cache; on a cache hit the main model reuses the stored KV instead of running on the cached tokens, so that output is never produced, and vLLM reruns the last cached block, the smallest unit the cache can give back, to obtain it. So bigger blocks recompute more of the shared prefix. For a prefix of 8,000 tokens it is 3,152 tokens with FP8 KV, 1,472 in the eventually adopted setting (KV BF16, GDN FP32), 656 with a BF16 GDN state.

Eventually, neither precision is adopted at the production maximum of 32 requests. FP8 KV adds KL and is slower under load. The BF16 GDN state is a useful lever under load, yet at a small accuracy cost; we therefore note it for a future concurrency requirement above 32 requests. (Update: Stage 15 tests the BF16 state again, on RC2 and together with a faster attention setting, where it is recommended under load as an opt-in.) Summary table:

| | KV cache FP8 | GDN state BF16 |
|---|---|---|
| KL against the adopted configuration | +2.8% [+1.4, +4.5], higher in every stratum | +0.3% [-1.0, +2.2] |
| Accuracy against RC1 (four runs) | +0.40 pp [-0.12, +0.93], 1 run: passes | -0.23 pp [-0.58, +0.12], 4 runs: passes |
| Accuracy against BF16's four runs | -0.02 pp [-0.61, +0.56], 1 run: passes | -0.65 pp [-1.08, -0.23], 4 runs: fails |
| TPOT at one request | -1.6% | -2.7% |
| Requests of 12K tokens that fit | 39 (adopted: 30) | 41 |
| Under load (Stage 12) | 7-16% slower | +17% throughput at 40 requests |
| Decision | not adopted | not adopted at this stage; tested again on RC2 in Stage 15: recommended under load, opt-in |

![Figure E5](figures/figE5_accuracy.png)

*Figure E5.* Pooled accuracy differences with 90% intervals, against RC1 and against BF16, the +/- 1 pp margin
shaded. The BF16 state's first run failed against BF16 by a hair; so did two of RC1's own four single runs, so one run could not decide. Four runs put it at -0.23 pp against RC1, enough to take the interval against BF16 to -1.08 pp.

**For a new model.**

- On a hybrid model, a cache dtype changes the memory layout: rebuild the serving engine's block size and check
  how prefix caching and capacity change.
- KL is measured in one forward pass over BF16's own responses (a prefill), not by letting the quantized model generate. That pass may not see errors that build up while decoding, like a recurrent state rounded after every token. Screen accuracy with enough runs.
- Before reading a single run's failure, check how often the reference model's own single runs fail the same test.

---

## Stage 12. Serving the recipe under load

*Code: [stages/12_load](../stages/12_load/README.md)*

Having made key decisions (KV cache, GDN state, speculative decoding) for the serving under a single-request scenario, we now want to verify how fast RC1 is with many concurrent requests, which settings should change with the load, and how much traffic the GPU can take. A production goal of at most 32 concurrent requests is set and 40 requests were measured as well. Note that under load the weights are read once per step for all requests, while each request's cache and state are read separately. Towards these goals, the following steps were taken:

1. Get a production-like request set: 400 requests (the shared instruction prefix plus a user request; 30% with a document, chart or photo), sampled as production does (temperature 0.7, top_p 0.95, top_k 20), no output cap. Every sweep point gets its own cache salt, so no prompt is reused across points while the shared prefix is reused within one, as in production.
2. Concurrency sweeps (using GuideLLM) at c = 1-64 requests in flight: speculation off, 2 and 4 drafts; the two cache variants of Stage 11 and both together.
3. Steady state only: a concurrency point starts all its requests at once and ends with a drain, so the reported values come from the window where the client really keeps c requests in flight (Figure T5).
4. Poisson arrivals: requests arriving at random at 25-100% of the saturation throughput, with request limits of 32 and 40.

![Figure T5](figures/figT5_window.png)

*Figure T5 (measured, c = 16).* Each line is one request: waiting for its first token (amber), then decoding (blue).
The first 16 start together and queue for prefill, so their TTFT measures the queue, not the server; after the last
request starts, fewer than 16 remain. Measured over the whole point, TTFT p95 came out at 6–10 s at c ≥ 16; over the
shaded window, 1.4–1.7 s.

**Result.**

![Figure E1](figures/figE1_concurrency.png)

*Figure E1.* Speculation pays at every concurrency level: with 4 drafts 2.2× the output rate up to 4 requests,
1.8× at 8 and 1.2× at 32-40. 2 drafts are as fast from 16 requests on, slower below, so 4 are kept. Past 40 the cache is full and throughput falls (hollow markers: preemptions). "Mode B" in the title means the sampled, mixed load described above.

The adopted configuration under load (RC1, request limit 40, steady state; RC2 and the optimized configurations are in Stage 15):

| Concurrent requests | Output tokens/s | TPOT p50 (ms) | TTFT p50 / p95 (s) | End-to-end p50 (s) | Peak KV-cache usage |
|---|---|---|---|---|---|
| 1 | 144 | 6.7 | 0.37 / 0.80 | 4.4 | 0.05 |
| 8 | 715 | 10.4 | 0.44 / 1.08 | 8.2 | 0.21 |
| 16 | 820 | 18.0 | 0.55 / 1.21 | 10.0 | 0.40 |
| 32 | 1,022 | 28.8 | 0.79 / 1.60 | 21.2 | 0.79 |
| 40 | 1,018 | 36.9 | 0.80 / 1.81 | 21.7 | 0.99 (2 preemptions) |

![Figure E4](figures/figE4_variants.png)

*Figure E4 (measured).* The cache variants under load. A preemption happens when the cache is full: vLLM frees a
running request's cache and recomputes it later, which costs time but not output. The adopted configuration has
headroom at 32 and fills at 40; at 48 it preempts 181 times. The BF16 state (green) never preempts up to 64 and is
17% faster at 40; FP8 KV (orange) is slower at every point, because of the prefix blocks of Figure T4.

- **The recipe holds under load.** With 4 drafts a decode step at 40 requests carries 200 tokens per GEMM call. There the FP8 units cost relatively more than at one token, but the GEMMs are a smaller part of a loaded step: the 129 FP8 units cost about 11% of GPU time at 40 requests (5% in decode steps, 6% in prefill), against about 20% at one. The cheaper allocations fail the gate, so B\*\*-20PB stays.

![Figure E3](figures/figE3_poisson.png)

*Figure E3 (measured).* Requests arriving at random. The server keeps up to 0.79 requests/s, 94% of the saturation
measured at 32 concurrent requests, with the first token under 1 s at the median and under 2.7 s at p95. RC1 with MTP
at 4 draft tokens, FlashInfer, a BF16 KV cache and an FP32 GDN state; solid lines are p50, dashed p95; only the
arrival window is measured (the drain is left out), and both request limits get the same arrival schedule.

| Arrival rate (requests/s) | TTFT p50 / p95 (s), limit 40 | limit 32 | TPOT p50 (ms), limit 40 | Most requests in flight, 40 / 32 |
|---|---|---|---|---|
| 0.22 | 0.44 / 1.14 | 0.44 / 1.15 | 7.7 | 9 / 9 |
| 0.39 | 0.55 / 1.64 | 0.55 / 1.64 | 9.8 | 17 / 14 |
| 0.56 | 0.61 / 1.91 | 0.61 / 1.91 | 12.3 | 18 / 18 |
| 0.67 | 0.72 / 2.13 | 0.72 / 2.23 | 16.4 | 25 / 30 |
| 0.79 | 0.91 / 2.68 | 0.94 / 3.55 | 23.9 | 40 / 32 |

The two limits differ only at the top rate, where random bursts exceed 32 requests: with 40 the TTFT tail is shorter
(2.68 against 3.55 s at p95), for a slightly longer TPOT tail. The request limit is 40.

**For a new model.**

- Load-test with production-like requests: the same prompt structure, images, sampling and no output cap.
- Report the steady state. Check how the client defines its metrics: GuideLLM's `time_per_output_token_ms` includes the time to the first token; its inter-token latency is the usual TPOT.
- Check the arrival process your load generator actually produces before reading a Poisson curve.
- Find the KV-cache limit (peak usage and preemptions), and set the request limit from the TTFT tail under random arrivals.
- Re-check the quantization recipe at the batch sizes production reaches.

---

## Stage 13. Profiling under load and quantizing the MTP draft layer

*Code: [stages/13_profiling](../stages/13_profiling/README.md)*

**Profiling under load.** RC1 was profiled in its production configuration with NVIDIA Nsight Systems, once with one 22K-token production request and once with 32 concurrent production requests - the main decode kernels were then also measured with Nsight Compute at one request. Under that setting (one request), a decoding step lasts 20.8 ms and produces up to 5 tokens: the weight GEMMs take 63% of the time and MTP drafting 21%. The GEMMs read the weights at 84-90% of the GPU's 1.79 TB/s DRAM peak, however, the SMs are underutilized - they are only about 10% busy, i.e. the step is limited by memory bandwidth. Given the quantized model, RC1 reads 22.9 GB per step against BF16's 67.8 GB, and its step is 2.3x shorter. At 32 requests the step lasts 61 ms and carries 160 tokens. In the concurrent-requests setting, the weights are read once for all requests, but each request's GDN state and KV cache are read separately, so the GDN layers take 31% of the step, attention 23% and the weight GEMMs only 28%. This explains why the BF16 GDN state of Stage 11 helps mainly under load, and why the recipe's FP8 upgrades cost relatively less there. In both cases the GPU does not wait for the CPU: due to CUDA graphs, a step is at most 2% longer than its kernel time.

**Why attention is slow under load.** FlashInfer's decode attention kernel divides the GPU between requests by a fixed rule: it cuts each request's KV sequence into 188 / (4 KV heads × number of requests) pieces, rounded down, and gives each piece of each head to one thread block, which runs on one SM. At one request this gives 47 pieces and fills the GPU. From 24 requests on it gives a single piece per request, so at 32 requests only 4 × 32 = 128 blocks are launched on 188 SMs (0.68 of a full *wave*), and each block has to read one request's whole history: the longest request keeps the step waiting while other SMs are idle. Nsight Compute shows it: attention uses only 29-35% of the DRAM bandwidth and 10-17% of the tensor cores, i.e. it is limited by neither. Stage 15 fixes this.

Kernel fusion was also investigated. Removing every small kernel (e.g. standalone activation quantization, tensor copies) would save at most 4% of a step at one request and 1.9% at 32 requests, which is too little for custom kernels to justify the effort, given that each kernel would need a new accuracy check.

In addition, two items outside fusion had a larger impact: the MTP draft layer, still in BF16 (11% of a one-request step), and the GEMMs with a 5,120-wide output (MLP down, attention and GDN output projections), which launch only 40 thread blocks on the GPU's 188 SMs and reach 69-77% of the bandwidth peak.

**Quantizing the MTP draft layer (RC2).** RC1 kept its draft layer in BF16. Speculative decoding only outputs tokens that the target model has verified, so the draft layer's precision can change the token acceptance rate (how many draft tokens are accepted), yet not the outputs. Therefore, RC2 was built: RC1 with the draft layer's eight linear weights (input projection, attention and MLP projections) in FP8 block, the scheme of RC1's own FP8 layers (down to 425 from 849 MB), and every target tensor unchanged. To verify, we checked that in eager mode and pinning FlashInfer's NVFP4 GEMM tactics, RC2's greedy outputs equal RC1's in 48 of 48 requests.

At startup, FlashInfer times several kernel variants for each NVFP4 GEMM shape (different tilings and orders of summation) and caches the fastest one, its `tactic`. Tactics compute the same product but add the partial sums in a different order, so they can differ in the last bits. vLLM keys this cache by the whole engine configuration, model path included, so a new checkpoint retunes its own tactics (17 of 112 differed here), which changes the last bits of the target's GEMMs; RC2's first attempt, on its own tactics, therefore failed (33 of 48 requests). Using RC1's tactics, at one request the decoding step is 5.9% shorter (from 20.02 down to 18.84 ms, paired per prompt), TPOT 5.6% lower, acceptance unchanged, and the KV cache 1% larger (since less GPU memory is now captured by the draft model). Under production load (two server starts per model, in the order RC1, RC2, RC2, RC1), the gain is clear at one request (+5.7% output tokens/s), while at 8-40 requests the expected saving of about 1.1 ms per step (1-3%) is within the difference between two starts of the same model; there is no regression anywhere (Figure E9).

Based on this, RC2 was adopted (at 32 requests: 1,027 output tokens/s, TPOT 29.2 ms), with the rest of the configuration unchanged. Absolute numbers move between test sessions: the same RC2 setup measured 986 tokens/s three weeks later (Stage 15), and 980-1,033 across all sessions. Only numbers from one session should be compared.

**The final checks of Stage 14 were run on RC1, whose target model RC2 shares.**

![Figure E9](figures/figE9_rc2.png)

*Figure E9.* RC2 against RC1 under production load: the engine step time (left) and output throughput (right) of each server start, divided by the mean of RC1's two starts at the same concurrency. The dashed line is the expected effect of the FP8 draft layer (−1.1 ms per step). At one request both RC2 starts sit on it; from 8 requests on, the two RC1 starts differ from each other about as much as RC2 differs from RC1. Server starts in the order RC1, RC2, RC2, RC1, all on RC1's NVFP4 tactics, in the final serving configuration (request limit 40). Hollow markers: preemptions.

**For a new model.**

- Profile at the production concurrency, not only at one request, before choosing what to optimize: the bottleneck moves from reading the weights to the per-request state.
- When comparing two checkpoints, pin the engine's GEMM tactics (FlashInfer's autotune cache): a new checkpoint retunes its own, which changes the last bits and makes identity checks fail for reasons unrelated to the model.

---

## Stage 14. Last checks and the serving configuration

*Code: [stages/14_final_checks](../stages/14_final_checks/README.md)*

Finally, an evaluation is run under production configuration (non-greedy decoding - temperature 0.7, full thinking budget) measuring performance on the AIME 2024 and 2025 evaluation tasks. As found at the start, AIME, which has answers that need long reasoning, had so far been run only greedily with a 15,000-token budget, which cut off almost half of the answers. Therefore:

1. Evaluated AIME 2024 + 2025 (60 problems), each answered 4 times with production sampling and up to the 32,768-token
   context, RC1 and BF16 served alike (FlashInfer, MTP with 4 drafts), 16 requests in flight, scored with the frozen
   tasks' answer filter.
2. The final quality check: the Stage 10 screening run, since FlashInfer and MTP are the only changes from RC1 as
   validated.
3. The serving configuration.

| Model | Correct, mean over 4 passes | AIME24 / AIME25 | Cut off by the context | Solved at least once / every time |
|---|---|---|---|---|
| BF16 | 82.1% | 86.7% / 77.5% | 41 of 240 | 54 / 41 of 60 |
| RC1 | 80.4% | 85.0% / 75.8% | 44 of 240 | 54 / 36 of 60 |

![Figure E8](figures/figE8_aime.png)

*Figure E8 (measured).* **RC1 − BF16 = −1.7 pp [−7.1, +3.3]** (95%, problems and passes resampled). On 46 of 60
problems both got the same number of passes right; RC1 got one fewer on 9 and one more on 5. A small loss in long
reasoning is possible, but 60 problems cannot separate it from zero. About 18% of answers in both models reach the
context limit and score 0, so the earlier greedy runs at 15K tokens understated both.

**The configuration** (the `final` profile of [serving.yaml](../configs/serving.yaml), the same for every band):

| Setting | Value | From |
|---|---|---|
| Model | RC2: RC1 with the MTP draft layer in FP8 | Stage 13 |
| Attention backend | FlashInfer | Stage 10 |
| Speculative decoding | MTP, 4 draft tokens | Stage 10; pays at every concurrency (Stage 12) |
| Prefix caching | on | Stage 10 |
| Prefill chunk | 8,192 tokens (vLLM's default) | Stages 10 and 12 |
| KV cache / GDN state | BF16 / FP32, as the checkpoint declares | Stage 11 |
| Request limit | 40 | Stage 12 |

**Recommended under load (opt-in):** the same configuration with the XQA 12-split and the GDN state in BF16, which gives +28% output tokens/s at 32 requests. Its one accuracy run passes the ±1 pp gate (-0.41 pp [-0.98, +0.16]), but the BF16 state on its own fails it over five runs (-0.69 pp [-1.10, -0.27]); see Stage 15.

**For a new model.**
- Check long reasoning with production sampling and the full context, several passes per problem, paired by problem;
  report it as a diagnostic with its interval.
- Look at how many answers hit the context or token budget before reading an accuracy.
- Before closing, list what was left out and under which condition it would pay. Here it was the BF16 recurrent state, for more load: Stage 15 takes it up.

---

## Stage 15. Serving optimizations on the RTX PRO 6000

*Code: [stages/15_serving_optimizations](../stages/15_serving_optimizations/README.md)*

The configuration of Stage 14 was chosen from the settings vLLM offers. The profiles of Stage 13 show that under load more than half of a decode step (attention 30% and the GDN state 31% at 32 requests) goes to two kernels that do not use the tensor cores and are slow for reasons that can be removed. We therefore tested three changes on RC2, one at a time and then together. Each can be switched off again: production is untouched until a change is adopted.

1. **Split each request's history across the whole GPU** (the XQA 12-split). The fixed rule of Stage 13 is replaced by 12 pieces per request at every load. At 32 requests this launches 1,536 blocks instead of 128 (8 waves instead of 0.68), so every SM has work and a long request is shared by several SMs. The number comes from timing the kernel alone on production-like shapes: 10-16 pieces are fastest at every load from 1 to 40 requests, and 12 is within 3.6% of the best everywhere. This gain under load depends on a shared prompt prefix: the timed requests share about 8K tokens of instructions, and without a shared prefix 12 pieces were about 8% slower than one at 32 long requests. It is a [small Python patch](../src/llmopt/serving/site/llmopt_xqa_split.py), enabled by an environment variable, without rebuilding FlashInfer.
2. **Store the GDN recurrent state in BF16** (`--mamba-ssm-cache-dtype bfloat16`), the option of Stage 11, now on RC2. Only the stored copy is 16-bit: the kernel reads the state, computes the step's 5 tokens in FP32 and rounds each state when it writes it. With speculative decoding, a step reads each state once and writes it 5 times, once per checked token, so that decoding can continue from whichever token is accepted. This traffic limits the kernel, so half the bytes save about half of its time.
3. **vLLM's fused GDN kernel**, which joins a chain of small kernels into one. vLLM builds it only with CUDA 13, so it needs a second serving image.

**Is the split exact?** Cutting the attention sum into pieces only changes the order of the additions. We compared the kernel's output on random inputs with an FP32 computation: the mean error is 1.3 × 10⁻⁵ with 12 pieces, against 1.0 × 10⁻⁵ with one. It is the same error FlashInfer already makes at one request (47 pieces), and less than half a BF16 step at these values. The outputs are not bit-identical. KL cannot check this change, because the KL path never runs the decode attention kernel (Stage 3's scores come from a prefill).

![Figure E10](figures/figE10_serving_optimizations.png)

*Figure E10 (measured).* Output throughput and time per token against concurrent requests, all configurations in one session except BF16 (one day earlier); mean of two server starts. "Items 1 + 2" are the 12-split and the BF16 state. Shaded: production's 32 requests up to the request limit of 40. Labels: gain of the CUDA 13 configuration over RC2.

| | RC2 (production) | + 12-split + BF16 state | + fused GDN kernel (CUDA 13) |
|---|---|---|---|
| Output tokens/s, 1 request | 149 | 154 (+3.9%) | 155 (+4.6%) |
| 8 requests | 723 | 795 (+9.9%) | 804 (+11.3%) |
| **32 requests** | 986 | **1,265 (+28.3%)** | 1,298 (+31.7%) |
| 40 requests | 1,043 | 1,295 (+24.2%) | 1,329 (+27.4%) |
| TPOT p50, 32 requests | 30.3 ms | 23.6 ms | 22.8 ms |
| KV-cache capacity (tokens) | 584,270 | 692,659 (+18.6%) | 692,311 |
| Peak cache use, 40 requests | 97% | 65% | 64% |
| Decode step, 32 requests (kernel time) | 59.9 ms | 43.3 ms | 43.4 ms |
| of which attention / GDN state | 17.7 / 18.8 ms | 10.6 / 8.4 ms | 10.6 / 8.9 ms |
| Accuracy against BF16 (90% interval) | -0.42 pp [-0.91, +0.07], 2 runs | -0.41 pp [-0.98, +0.16], 1 run | -0.84 pp [-1.32, -0.36], 2 runs |

- **The two changes help each other.** The 12-split alone gives 2-3% at 32-40 requests, within the difference between two server starts. On top of the BF16 state it gives 6-8%, because attention is then a larger part of a shorter step.
- **The fused kernel is not worth a second image under load.** It removes 336 of 1,513 kernel launches per step, which saves 1.8% at one request. At 32 requests the step is unchanged, because it still writes the same 5 states.
- **The cost is accuracy.** The BF16 state on its own, over five runs, is at -0.69 pp [-1.10, -0.27] against BF16. It fails the ±1 pp gate, and no number of runs would change that: the interval cannot become much narrower than ±0.4 pp, and -0.69 - 0.4 is below -1. For this change only, a temporary gate of ±1.5 pp was set, which it passes. Whether to accept it is a decision about quality, not a measurement.
- **One run cannot decide the gate.** RC2's own single run fails it (-0.50 pp [-1.10, +0.10]), and passes together with RC1's run, the same target model. The CUDA 13 configuration failed the RealWorldQA floor in its first run (-1.93 pp) and scored +0.16 pp in its second.
- Other GEMM libraries (`--linear-backend`) were also tested and rejected: none is faster under load.

**Status.** Production still runs the configuration of Stage 14. The configuration recommended under load, and the baseline for further work, is RC2 with the 12-split and the BF16 state on the CUDA 12.9 image. It stays opt-in: its single run passes the ±1 pp gate, but the BF16 state on its own does not. To enable it, start the server with the `under_load` profile (`python -m llmopt.serving.launch --model <checkpoint> --profile under_load`), which sets `LLMOPT_XQA_SPLIT=fixed:12` and `--mamba-ssm-cache-dtype bfloat16`. To go back, use the `final` profile.

**What comes next.** Three items, each followed by a load test at 32-128 concurrent requests:

1. *Write fewer GDN states:* keep one state per request and recompute the accepted tokens from it, i.e. 1 read and 1 write per step instead of 1 and 5. Estimated saving: 12% of a step at 32 requests. It can also free cache memory, since each request now holds 6 copies of its state (Figure T4b).
2. *GEMM tiles for the 5,120-wide projections* (Stage 13): FlashInfer already has tiles that would fill the GPU, but its startup timing does not choose them. We suspect that it times each variant with the weights already in the GPU's L2 cache, while in production they come from DRAM.
3. *SageAttention3*, attention computed in NVFP4: FlashInfer has such a kernel, but it does not fit this model as it is, so only a short test is planned.

**For a new model.**

- Read the launch size (waves) of every large kernel at the production concurrency. A kernel that is limited neither by memory nor by compute often has too few thread blocks, and that can be a launch rule rather than the kernel itself.
- Test changes alone and together: a small gain can grow once another bottleneck is removed.
- Keep every change opt-in with a one-line way back, and check in the server log that it is really active. A patch of a library's internal function can silently stop working after an upgrade.
- If a gate is relaxed for one change, write down for which one and until when, and keep reporting the original gate.

---

## Applying the pipeline to a new model

The order matters: each step produces what the next one needs.

1. **Fix the decision rule first:** the gate, the speed metric, and "fastest that passes".
2. **Calibrate the evaluation:** BF16 twice under candidate settings; margins from that noise; one run per folder.
3. **Build data:** strata weighted by production, responses from the BF16 model, disjoint calibration and scoring.
4. **Build the proxy:** a BF16 top-k reference cache, a noise floor, the engine gap, bit-exact fake quantization.
5. **Diagnose:** activation statistics, small-unit ablations (speed and KL), block ablation, fused-group checks.
6. **Find the best zero-cost recipe:** round-to-nearest first, then GPTQ, smoothing and scale tricks, screened by
   KL and decided on the benchmarks, with enough runs.
7. **If it fails, price and value the upgrades:** a validated latency cost model from the engine's own layers; a
   per-unit gain database in the quantized model; an additivity check.
8. **Allocate and measure:** several budgets from one ranked list; build and measure each; the cheapest that passes.
9. **Ship:** one build script with checks, a bit-exact reproduction, stored calibration statistics, a validation
   report.
10. **Serve one request fast:** check reproducibility across server starts; prefix caching; speculative decoding with
    the model's own draft layer and an attention backend suited to multi-token steps; screen accuracy for anything that
    changes the numerics.
11. **Cache precisions:** rebuild the memory layout for each dtype; KL and several accuracy runs, since KL may miss
    errors that build up while decoding.
12. **Load-test:** production-like requests, steady-state metrics, a checked arrival process; find the cache limit,
    set the request limit, re-check the recipe at the batch sizes reached.
13. **Profile and trim:** profile one request and the production concurrency; size fusions by their ceiling before
    writing kernels; quantize the draft layer, gated by output identity with pinned GEMM tactics.
14. **Final checks:** long reasoning with production sampling and the full context; ship one configuration per set of
    settings, with the expected performance per band.
15. **Optimize the serving kernels:** from the loaded profile, fix launch rules and state traffic with opt-in changes;
    measure them alone and together, in one session; report the original gate even if it is relaxed for one change.

---

## Pitfalls we hit

| Pitfall | Symptom | Fix |
|---|---|---|
| Timeout with retries in the evaluation client | BF16 looked 2.9 pp better on MMMU than it is | Longer timeout, no re-sampling, identical settings for every model |
| Different KV-cache dtypes across models | Accuracy differences not caused by the weights | BF16 KV cache for every compared model |
| A fused pair without a shared scale (GDN `in_proj_qkv` + `in_proj_z`) | vLLM keeps one scale and mis-scales the other projection, with only a warning | Link their scales during calibration; check fused groups in every build (fix proposed upstream: llm-compressor PR #3408) |
| Stale M-RoPE offset in calibration | Text samples after an image sample got wrong positions; 28 of 400 activation scales moved, one by 22% | Pass explicit positions for text samples |
| llm-compressor's norm swap for offset norms | 88.7% of the norm weights rounded during calibration | Keep the swapped weight in FP32 |
| Eager attention during calibration | Out of memory on 32K-token samples | Keep SDPA where the mask is not traced |
| Timing NVFP4 without the server's autotuning | Upgrade costs off by about 2× | Time with the same autotuning cache as the server |
| Kernel autotuning in calibration | Fresh calibrations differ in the last bit | Persist the kernel cache; check weights and scales separately |
| Comparing outputs across server starts in compiled mode | Greedy outputs differ although nothing changed | Compare outputs in eager mode; measure latency compiled |
| Comparing serving settings across server starts | About ±5% in throughput between identical starts | Re-run the baseline in the same session |
| Measuring a concurrency point over its whole span | TTFT p95 of 6–10 s and diluted throughput, from the ramp-up and the drain | Report the steady window (Figure T5) |
| GuideLLM's `time_per_output_token_ms` | "TPOT" includes the time to the first token | Use its inter-token latency |
| GuideLLM 0.8.1's Poisson profile with several workers | Arrivals in clusters of 10; realized rates 8–50% off | One worker for Poisson points (fixed upstream after 0.8.1) |
| An FP8 KV cache on a hybrid model with prefix caching | Faster at one request, slower under load | The block size doubles and prefix caching keeps less (Figure T4): measure under load |
| Judging a cache precision by KL alone | The BF16 recurrent state had unchanged KL but cost 0.2 pp | Screen accuracy with several runs |
| One accuracy run against a four-run reference | A run "fails" that the model's own runs fail half the time too | Compare with the reference's single-run spread; add runs |
| A new checkpoint or flag retunes FlashInfer's GEMM tactics | Outputs and some timings change although the model did not (17 of 112 tactics differed for RC2) | Start the new configuration once, copy the reference's tactics into its cache ([`seed_tactics.py`](../stages/13_profiling/seed_tactics.py)), check that the log says "0 new" |
| Two CUDA versions sharing one kernel cache | The CUDA 13 server loaded attention libraries built for CUDA 12 | A separate cache folder per image |
| Attention launched with one block per request and head | Decode attention slow under load, with memory and compute both idle | Split each request's history (Stage 15); check waves in Nsight Compute |

---

## Glossary

- **NVFP4:** 4-bit floating point (E2M1) in blocks of 16 values, each block with an FP8 scale, plus one FP32 global
  scale per tensor. W4A4 = weights and activations both in NVFP4.
- **FP8 block:** 8-bit floating point (E4M3) weights with one scale per 128 × 128 block; activations quantized on the
  fly per group of 128 values.
- **Unit:** one of the 256 quantized weight matrices of the 64 decoder layers, as vLLM runs them; fused projections
  (attention's q/k/v, the MLP's gate/up, GDN's `in_proj_qkv` + `in_proj_z`) form one unit. Four per decoder layer;
  the `lm_head` and GDN's `in_proj_ba` are not units.
- **KL (to BF16):** how far the model's next-token distribution is from BF16's, averaged over positions.
- **Noise floor:** the KL between two BF16 runs that differ only in batching and padding; the unit KL is reported in.
- **Engine gap:** BF16 served by vLLM against BF16 in HF transformers.
- **Fake quantization:** quantize-then-dequantize inside the BF16 model, to score a configuration without building it.
- **Pooled:** all 4,165 items of the four decision tasks as one set, each item counting once.
- **Gate:** pooled 90% interval within ±1 pp, and no task below −3 pp.
- **Four Over Six:** per block, scale the maximum to 6 or to 4, whichever gives the smaller error.
- **Smoothing:** divide activation channels by a factor and multiply the weight columns by it, moving outliers into
  the weights.
- **MTP:** the model's built-in multi-token-prediction layer, used as a draft model for speculative decoding.
- **Speculative decoding:** a cheap draft proposes several tokens and one pass of the full model checks them; the
  accepted ones and one token of the model's own are kept (Figure T3). **Acceptance length:** tokens kept per step.
- **TTFT, TPOT, e2e:** time to the first output token; time per output token after the first; a request's end-to-end
  time.
- **Prefix caching:** reusing the cached K/V and state of a prompt's beginning already seen in an earlier request.
  **Cache salt:** a per-request value that keeps requests from sharing cached prefixes across sweep points.
- **KV cache, recurrent state:** the per-request memory of the full-attention layers (grows with the tokens) and of the
  GDN layers (fixed size).
- **Concurrency c, band:** requests in flight at once; a range of c served with one configuration.
- **Steady state:** the part of a load test in which the client keeps c requests in flight (Figure T5).
- **Preemption:** when the cache is full, vLLM frees a running request's cache and recomputes it later.
- **Poisson arrivals:** requests arriving independently at random at a given average rate. **Saturation:** the
  throughput at which the server cannot keep up.
- **Request limit:** vLLM's `max_num_seqs`, the most requests decoded at once; more wait in a queue.
- **Length and batch settings, and how they relate.** One is a property of the model, three of the server, two of
  the client:
  - **`max_position_embeddings`** (model config): the longest sequence the model was built for, 262,144 tokens for
    Qwen3.8-27B. An upper bound for everything below.
  - **`max_model_len`** (server): the longest request the server accepts, prompt plus
    output; 32,768 here. Must be ≤ `max_position_embeddings`. Longer requests are rejected, and the server must have
    room in its KV cache for at least one request of this length.
  - **`max_tokens`** (client, per request): the most output tokens
    one request may generate. Prompt + `max_tokens` must be ≤ `max_model_len`; with no `max_tokens`, vLLM allows the
    rest of the context. With `ignore_eos` the request generates exactly this many.
  - **`max_num_seqs`** (server): the request limit, the most requests in the running batch at once
    (40 here). It caps how many requests the server works on in parallel.
  - **`max_num_batched_tokens`** (server): the most tokens one engine step processes,
    summed over all running requests (8,192 here). A decoding request adds 1 token per step (5 with MTP k = 4); a
    prompt being prefilled adds up to the rest of this budget, so long prompts are prefilled in chunks over several
    steps (chunked prefill).
  - **`--batch_size`** (client, lm-eval): how many prompts lm-eval puts into one HTTP request; it is not the server's
    batch. How many requests the harness keeps in flight is its concurrency (lm-eval's `num_concurrent`).
  - **How they combine:** the server's actual batch is dynamic. At every step it runs up to `max_num_seqs` requests
    and up to `max_num_batched_tokens` tokens, and only as many requests as the KV cache can hold: 567,608 tokens
    here, so 17 requests at 32K or about 35 at 8K. Whichever limit is hit first sets the batch; requests beyond it
    wait (or, when the cache fills during decoding, are preempted). The client sets how many requests are offered
    (its concurrency) and how long each may get (`max_tokens`); the server never exceeds `max_model_len` per request.
- **SM, thread block, wave:** the GPU has 188 processor units (SMs). A kernel is launched as a grid of thread blocks;
  for the large kernels here one SM runs one block at a time, so 188 blocks fill the GPU once: one wave. Below one wave, SMs are idle.
- **XQA, splits:** FlashInfer's attention kernel for decoding on this GPU, and the number of pieces it cuts each
  request's KV sequence into (12 in Stage 15).
- **Tactic:** the variant (tile size, scheduling) FlashInfer picks for a GEMM shape by timing them at startup.
- **Session:** measurements taken back to back on the same machine, driver, images and tactics. Only numbers of the
  same session are compared.

---

## Where things are

| What | Where |
|---|---|
| The scripts of each stage, with instructions | [stages/](../stages) |
| The package they share | [src/llmopt/](../src/llmopt) |
| Evaluation gate | [gate.yaml](../configs/gate.yaml), [gate.py](../stages/01_evaluation/gate.py) |
| Calibration strata, sources and weights | [data.yaml](../configs/data.yaml) |
| Your application: request mix, lengths, prompts | [application.yaml](../configs/application.yaml), [examples/application/](../examples/application/README.md) |
| Fake quantization | [src/llmopt/fq/](../src/llmopt/fq), tested by [test_formats.py](../tests/test_formats.py) |
| Cost model, gain database, allocation | [stage 6](../stages/06_latency_model/README.md), [stage 7](../stages/07_upgrade_database/README.md), [stage 8](../stages/08_allocation/README.md) |
| The recipe and build script | [recipe.yaml](../configs/recipe.yaml), [apply_recipe.py](../stages/09_build/apply_recipe.py) |
| The serving configurations | [serving.yaml](../configs/serving.yaml) |
| Measured tables behind this tutorial | [reference/](../reference/README.md) |
| Docker images | [docker/](../docker/README.md) |

---

## References

References cited in parentheses in the text above, in order of appearance.

1. McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika*, 12(2), 153–157. <https://doi.org/10.1007/BF02295996> (Stage 1)
2. Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70. <https://www.jstor.org/stable/4615733> (Stage 1)
3. Frantar, E., Ashkboos, S., Hoefler, T., Alistarh, D. (2022). GPTQ: Accurate post-training quantization for generative pre-trained transformers. arXiv:2210.17323. <https://arxiv.org/abs/2210.17323> (Stage 5)
4. Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., Han, S. (2022). SmoothQuant: Accurate and efficient post-training quantization for large language models. arXiv:2211.10438. <https://arxiv.org/abs/2211.10438> (Stage 5)
5. Lin, J., Tang, J., Tang, H., Yang, S., Dang, X., Han, S. (2023). AWQ: Activation-aware weight quantization for LLM compression and acceleration. arXiv:2306.00978. <https://arxiv.org/abs/2306.00978> (Stage 5)
6. Cook et al. (2026). Four Over Six NVFP4 weight scales. arXiv:2512.02010. <https://arxiv.org/abs/2512.02010>; reference implementation <https://github.com/mit-han-lab/fouroversix> (Stage 5)