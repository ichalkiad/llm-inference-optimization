"""
The Hugging Face side of the pipeline: loading the BF16 model, turning stored records into its exact inputs, and reading
hidden states and log-probabilities from it.

A record is one stored sequence: {"id", "stratum", "prompt_token_ids", "output_token_ids", "image"?: {"path"},
"prefix_tokens"?, "prefix_id"?}. Prompt and output ids are exactly what the serving engine processed. Images are re-read
from their files and processed by the checkpoint's own image processor; the number of image tokens this gives must equal
the number of image placeholders in the stored ids, or the record is rejected.
"""

from pathlib import Path

import torch

from llmopt import config


def load_model(path=None, device="cuda", dtype=torch.bfloat16, attention="sdpa"):
    """The BF16 model. path "tiny": a small random model of the same architecture, for tests on a CPU."""
    if str(path) == "tiny":
        return tiny_model().to(device)
    from transformers import AutoModelForImageTextToText
    model = AutoModelForImageTextToText.from_pretrained(str(config.model_path(path)), dtype=dtype,
                                                        attn_implementation=attention, device_map=device)
    return model.eval()


def tiny_model(seed=0):
    """
    A randomly initialized model with the real architecture, tokenizer ids and layer types, in small sizes. Only the
    model's config.json is needed. On a machine without a GPU, set USE_HUB_KERNELS=0 and keep fla and causal-conv1d
    out of the environment, so that transformers uses its plain PyTorch path (tests/conftest.py does this).
    """
    from transformers import AutoConfig, AutoModelForImageTextToText
    c = AutoConfig.from_pretrained(str(config.model_path(weights=False)))
    t = c.text_config
    t.hidden_size, t.intermediate_size, t.num_hidden_layers = 256, 512, 4
    t.layer_types = t.layer_types[:4]
    t.num_attention_heads, t.num_key_value_heads, t.head_dim = 4, 2, 64
    t.linear_num_key_heads, t.linear_key_head_dim = 2, 32
    t.linear_num_value_heads, t.linear_value_head_dim = 4, 32
    v = c.vision_config
    v.depth, v.hidden_size, v.intermediate_size, v.num_heads, v.out_hidden_size = 2, 64, 128, 2, 256
    if getattr(v, "deepstack_visual_indexes", None):
        v.deepstack_visual_indexes = []
    torch.manual_seed(seed)
    return AutoModelForImageTextToText.from_config(c).to(torch.bfloat16).eval()


def _implementation(fn, depth=0):
    """The function a transformers kernel wrapper calls; the wrapper keeps it in the closure variable
    `implementation`, while __wrapped__ always points at the PyTorch fallback."""
    code, closure = getattr(fn, "__code__", None), getattr(fn, "__closure__", None)
    if depth > 6 or code is None or not closure:
        return None
    cells = dict(zip(code.co_freevars, closure))
    if "implementation" in cells:
        return cells["implementation"].cell_contents
    for cell in cells.values():
        try:
            inner = cell.cell_contents
        except ValueError:
            continue
        found = _implementation(inner, depth + 1) if callable(inner) and inner is not fn else None
        if found is not None:
            return found
    return None


def check_fast_kernels():
    """Raises unless transformers uses the fla and causal-conv1d kernels for the Gated DeltaNet layers: its PyTorch
    fallback is far too slow for the full model."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    names = {}
    for fn in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule"):
        wrapped = getattr(m, fn, None)
        names[fn] = getattr(_implementation(wrapped) or wrapped, "__module__", "?")
    if any(v.startswith("transformers") for v in names.values()):
        raise SystemExit(f"fla / causal-conv1d are not in use ({names}): run in the quantization image (docker/)")
    return names


# --- records --------------------------------------------------------------------------------------------------------

def repeated_prefix_tokens(records):
    """
    Per record, how many leading positions to leave out of calibration statistics. Records that start with the same long
    prompt prefix ("prefix_tokens", and "prefix_id" if a stratum has several) would otherwise count it once each and
    dominate: the first record of each prefix counts in full, the others only from the end of the prefix.
    """
    seen, out = set(), []
    for record in records:
        length = int(record.get("prefix_tokens") or 0)
        key = (record["stratum"], record.get("prefix_id"))
        out.append(length if length and key in seen else 0)
        if length:
            seen.add(key)
    return out


class Sequences:
    """Turns stored records into model inputs."""

    def __init__(self, model=None, data=None):
        from transformers import AutoConfig, AutoImageProcessor
        path = str(config.model_path(None if str(model) == "tiny" else model, weights=False))
        self.data = Path(data or config.path("data"))
        self.config = AutoConfig.from_pretrained(path)
        self.image_token = self.config.image_token_id
        self.merge = self.config.vision_config.spatial_merge_size
        self.processor = AutoImageProcessor.from_pretrained(path)

    def inputs(self, record, device="cpu"):
        """(model inputs, prompt length, image mask [T])."""
        from PIL import Image
        ids = torch.tensor(record["prompt_token_ids"] + record["output_token_ids"], dtype=torch.long)
        image_mask = ids == self.image_token
        # modality per position, as the processor builds it (0 text, 1 image): needed for M-RoPE with images
        batch = {"input_ids": ids.unsqueeze(0).to(device),
                 "mm_token_type_ids": image_mask.long().unsqueeze(0).to(device)}
        if image_mask.any():
            if not record.get("image"):
                raise ValueError(f"{record['id']}: image tokens but no image")
            picture = Image.open(self.data / record["image"]["path"]).convert("RGB")
            processed = self.processor(images=[picture], return_tensors="pt")
            grid = processed["image_grid_thw"]
            expected = int(grid.prod(-1).sum()) // (self.merge ** 2)
            if expected != int(image_mask.sum()):
                raise ValueError(f"{record['id']}: {int(image_mask.sum())} image tokens in the ids, the processor "
                                 f"gives {expected}")
            batch["pixel_values"] = processed["pixel_values"].to(device)
            batch["image_grid_thw"] = grid.to(device)
        return batch, len(record["prompt_token_ids"]), image_mask

    @staticmethod
    def scored_positions(record):
        """Positions whose next token lies in the response (thinking included): P-1 ... P+R-2."""
        p, r = len(record["prompt_token_ids"]), len(record["output_token_ids"])
        return torch.arange(p - 1, p + r - 1)


# --- forwards -------------------------------------------------------------------------------------------------------

class _Captured(Exception):
    pass


def language_inputs(model, batch):
    """
    What the composite model passes to its language model for this batch: token embeddings with the vision features
    scattered in, and explicit positions. llm-compressor's sequential pipeline traces the signature of the first sample
    only, so feeding these gives text and image samples one signature.

    Positions are always explicit. For a text sample the composite model passes None, and llm-compressor's pipeline would
    then rebuild them with the M-RoPE offset cached from the last image sample: wrong positions, and activation scales
    up to 22% off. That cache is cleared here too.
    """
    captured = {}

    def hook(module, args, kwargs):
        embeds, positions = kwargs["inputs_embeds"], kwargs["position_ids"]
        if positions is None:
            positions = torch.arange(embeds.shape[1], device=embeds.device).view(1, 1, -1).expand(
                4, embeds.shape[0], -1)
        captured.update(inputs_embeds=embeds, position_ids=positions)
        raise _Captured

    handle = model.model.language_model.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        with torch.no_grad():
            model.model(**batch)
    except _Captured:
        pass
    finally:
        handle.remove()
        model.model.rope_deltas = None
    return captured


def hidden_states(model, batch):
    """Final hidden states [T, H] of the language model (no logits are materialized)."""
    with torch.no_grad():
        return model.model(**batch, use_cache=False, return_dict=True).last_hidden_state[0]


def logprobs(model, hidden, positions, chunk=2048):
    """Yields (start, full-vocabulary log-probabilities in FP32) for chunks of the positions."""
    with torch.no_grad():
        for start in range(0, len(positions), chunk):
            h = hidden[positions[start:start + chunk].to(hidden.device)]
            yield start, torch.log_softmax(model.lm_head(h).float(), dim=-1)


def topk_logprobs(model, hidden, positions, k):
    """Top-k token ids and normalized log-probabilities at the positions."""
    ids, values = [], []
    for _, logp in logprobs(model, hidden, positions):
        top = logp.topk(k, dim=-1)
        ids.append(top.indices.to(torch.int32).cpu())
        values.append(top.values.cpu())
    return torch.cat(ids), torch.cat(values)
