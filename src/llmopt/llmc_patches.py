"""
Four corrections to llm-compressor 0.14.0 for Qwen3.5 / Qwen3.8 checkpoints. Use them around every oneshot call:

  with llmc_patches.applied():
      oneshot(...)

1. Fused Gated DeltaNet projections. llm-compressor links the NVFP4 weight global scales of fused layers by name (q/k/v,
   gate/up, ...), but not in_proj_qkv + in_proj_z, which vLLM runs as one matrix with one global scale. Unlinked, vLLM
   keeps the larger scale and mis-scales the other projection, with only a warning.
2. Exact offset norms. Qwen3.5's norms compute x * (1 + w). For calibration llm-compressor swaps them for x * w' with
   w' = 1 + w stored in BF16 and restores w = w' - 1 afterwards, which rounds most of the norm weights. Keeping w' in
   FP32 makes the calibration forward equal the model's, and the original weights come back bit for bit.
3. SDPA attention. llm-compressor forces eager attention during calibration, which materializes every head's T x T
   scores: out of memory on 32K-token samples. The masks go straight into the decoder layers, which are not traced, so
   keeping SDPA is safe here.
4. Repeated prefixes counted once in GPTQ's Hessians. Records that share a long prompt prefix would weigh it once each.
   With token_masks (prefix_masks()), only the first record of each prefix contributes it.
"""

import contextlib

import torch

from llmopt.model import repeated_prefix_tokens

GDN_PAIR = ("in_proj_qkv", "in_proj_z")


def _fp32_offset_norm_init(self, original, config):
    torch.nn.Module.__init__(self)
    self.eps = original.eps
    self._orig_dtype = original.weight.dtype
    self._orig_weight = original.weight.data.clone()
    self.weight = torch.nn.Parameter(1.0 + original.weight.data.float())
    self._initial = self.weight.data.clone()


def _exact_offset_norm_restore(self, original):
    weight = self.weight.data.to(self._initial.device)
    if torch.equal(weight, self._initial):       # not smoothed: the original weight, bit for bit
        original.weight.data = self._orig_weight.to(original.weight.device)
    else:                                         # smoothed: computed in FP32, rounded once
        original.weight.data = (weight.float() - 1.0).to(self._orig_dtype).to(original.weight.device)
    return original


@contextlib.contextmanager
def _keep_attention(model):
    yield


def prefix_masks(records):
    """Per calibration record, in the loader's order: None (every position counts), or a mask that leaves out a prefix
    an earlier record already contributed."""
    masks = []
    for record, skip in zip(records, repeated_prefix_tokens(records)):
        mask = None
        if skip:
            mask = torch.ones(len(record["prompt_token_ids"]) + len(record["output_token_ids"]), dtype=torch.bool)
            mask[:skip] = False
        masks.append(mask)
    return masks


def _masked_accumulate(original, masks):
    def accumulate(inp, module, hessian, num_samples):
        from llmcompressor.core import active_session
        index = active_session().state.current_batch_idx
        mask = masks[index] if 0 <= index < len(masks) else None
        if mask is not None:
            if inp.shape[-2] != mask.numel():
                raise ValueError(f"token mask of sample {index}: {mask.numel()} positions, input {tuple(inp.shape)}")
            inp = inp[..., mask.to(inp.device), :]
        return original(inp, module, hessian, num_samples)
    return accumulate


@contextlib.contextmanager
def applied(fuse_gdn=True, exact_norms=True, sdpa=True, token_masks=None):
    """Apply the patches for the duration of the block, then restore llm-compressor as shipped. token_masks (patch 4):
    prefix_masks(records), one entry per calibration sample in the loader's order."""
    from llmcompressor.modeling.offset_norm import CalibrationOffsetNorm
    from llmcompressor.modifiers.gptq import base as gptq_base
    from llmcompressor.observers import helpers
    from llmcompressor.utils import helpers as utils_helpers
    added = fuse_gdn and GDN_PAIR not in helpers.FUSED_LAYER_NAMES
    original_init, original_restore = CalibrationOffsetNorm.__init__, CalibrationOffsetNorm.restore
    original_eager = utils_helpers.use_eager_attention
    original_accumulate = gptq_base.accumulate_hessian
    if added:
        helpers.FUSED_LAYER_NAMES.append(GDN_PAIR)
    if exact_norms:
        CalibrationOffsetNorm.__init__ = _fp32_offset_norm_init
        CalibrationOffsetNorm.restore = _exact_offset_norm_restore
    if sdpa:
        utils_helpers.use_eager_attention = _keep_attention
    if token_masks is not None:
        gptq_base.accumulate_hessian = _masked_accumulate(original_accumulate, token_masks)
    try:
        yield
    finally:
        if added:
            helpers.FUSED_LAYER_NAMES.remove(GDN_PAIR)
        CalibrationOffsetNorm.__init__, CalibrationOffsetNorm.restore = original_init, original_restore
        utils_helpers.use_eager_attention = original_eager
        gptq_base.accumulate_hessian = original_accumulate
