# Your application's prompts

`prompts.jsonl` holds the prompts of the "application" stratum: the traffic you expect, which weighs 40% in the KL
objective. The 12 prompts here are **invented** (a help desk for a fictional public library), so that the pipeline runs
as shipped. Replace them with your own.

One JSON object per line:

| Field | Meaning |
|---|---|
| `messages` or `prompt` | Chat messages in the OpenAI format, or a single user prompt |
| `kind` | The request kind, as named in `configs/application.yaml` (`short`, `long`, ...) |
| `id` | Optional name |
| `prefix_id` | Optional. Prompts that start with the same long instructions share one; the prefix is then counted once in the calibration statistics. Default: all prompts share one |
| `tools` | Optional tool definitions in the OpenAI format |

An image goes into a message's content list as `{"type": "image", "image": "photo.png"}`, with the path relative to this
file. The pipeline handles one image per prompt.

Use a few hundred prompts if you can: 32 go to calibration, 32 to scoring, and the rest measure how long the answers are.
Vary what real users vary (request, language, length, attachments) and keep what is fixed (your instructions). **Remove
personal data first:** the pipeline does not filter these prompts, and stores them in `workspace/data/`.
