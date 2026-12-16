"""
A split rule for FlashInfer's XQA decode attention kernel (`kernel_mha`) that fills the GPU under load, applied from
Python without rebuilding FlashInfer (0.6.18).

FlashInfer cuts every request's KV sequence into
    splits = min(max(1, sm_count // (batch * kv_heads)), ceil(max_seq_len / tile))
pieces and launches one thread block per piece and head group. With 188 SMs and 4 KV heads that is 47 pieces at one
request, but a single piece from 24 requests on: 96-160 blocks on 188 SMs, each reading one request's whole history.

The kernel uses `sm_count` only in that rule. This module wraps the name `xqa` inside flashinfer.decode and passes
`splits * batch * kv_heads` instead, so the integer division returns exactly the count asked for. Every other argument,
the kernel and its workspace are FlashInfer's own. The sum is added up in another order, so outputs are not bit-identical.

LLMOPT_XQA_SPLIT (unset, empty or "off": not installed):
    fixed:N        N splits for every call. fixed:12 is the tested setting: 10-16 were fastest at every batch size from
                   1 to 40, and 12 within 3.6% of the best (stages/15_serving_optimizations/split_bench.py). CUDA graphs
                   are captured per batch size, not per sequence length, so a constant is as good as a rule can be.
    table:B=s,...  splits per batch size; other sizes keep FlashInfer's rule.
    wave           the smallest count whose launch fills whole waves best, up to LLMOPT_XQA_MAX_WAVES waves (default 4).
LLMOPT_XQA_LOG=0 silences the log.

Safety: partial results go to the scratch part of vLLM's FlashInfer workspace. A count whose partials could exceed it, at
a conservative 64 KiB per sub-sequence, is not used. On any error the call falls back to FlashInfer's own rule.
"""

import functools
import math
import os
import sys

SCRATCH_PER_SUBSEQUENCE = 64 * 1024      # the kernel stores at most 64 rows x 256 values x 2 bytes + 0.5 KiB each
ROWS_PER_BLOCK = 32                      # query rows (tokens x heads per group) of one thread block
_logged = set()


def _log(message):
    if os.environ.get("LLMOPT_XQA_LOG", "1") != "0":
        print(f"[llmopt_xqa_split] {message}", file=sys.stderr, flush=True)


def parse_rule(text=None):
    """(kind, parameter), or None when the patch is off."""
    text = (os.environ.get("LLMOPT_XQA_SPLIT", "") if text is None else text).strip()
    if text in ("", "off", "0"):
        return None
    kind, _, value = text.partition(":")
    if kind == "fixed":
        return kind, max(1, int(value))
    if kind == "table":
        return kind, {int(b): int(s) for b, s in (pair.split("=") for pair in value.split(","))}
    if kind == "wave":
        return kind, float(os.environ.get("LLMOPT_XQA_MAX_WAVES", "4"))
    raise ValueError(f"LLMOPT_XQA_SPLIT: unknown rule {text!r} (fixed:N, table:B=s,..., wave, off)")


def original_splits(sm_count, batch, kv_heads):
    return max(1, sm_count // (batch * kv_heads))


def choose_splits(rule, sm_count, batch, kv_heads, token_blocks=1):
    """Splits per request, before the kernel's own cap by sequence length."""
    default = original_splits(sm_count, batch, kv_heads)
    if rule is None:
        return default
    kind, value = rule
    if kind == "fixed":
        return value
    if kind == "table":
        return value.get(batch, default)
    per_split = batch * kv_heads * token_blocks

    def fill(splits):
        blocks = splits * per_split
        return blocks / (math.ceil(blocks / sm_count) * sm_count)
    best = default
    for splits in range(default + 1, int(value * sm_count // per_split) + 1):
        if fill(splits) > fill(best) + 1e-9:
            best = splits
    return best


def _sm_count_for(rule, sm_count, batch, kv_heads, heads, tokens, scratch_bytes):
    """The sm_count to pass for one call shape; the original one when nothing changes."""
    token_blocks = max(1, math.ceil(tokens * (heads // kv_heads) / ROWS_PER_BLOCK))
    default = original_splits(sm_count, batch, kv_heads)
    splits = choose_splits(rule, sm_count, batch, kv_heads, token_blocks)
    if splits == default:
        return sm_count
    blocks = splits * batch * kv_heads * token_blocks
    if blocks * SCRATCH_PER_SUBSEQUENCE > scratch_bytes:
        _log(f"batch {batch}, {tokens} tokens: {splits} splits may not fit the workspace; keeping {default}")
        return sm_count
    _log(f"batch {batch}, {tokens} tokens: splits {default} -> {splits} "
         f"({default * batch * kv_heads * token_blocks} -> {blocks} thread blocks, {sm_count} SMs)")
    return splits * batch * kv_heads


def _wrap(original, rule):
    decided = {}                         # call shape -> sm_count

    @functools.wraps(original)
    def xqa(*args, **kwargs):
        # flashinfer.decode calls xqa(q, k_cache, v_cache, page_table, seq_lens, output, workspace, semaphores,
        # num_kv_heads, page_size, **options)
        try:
            if len(args) != 10 or kwargs.get("sm_count") is None:
                raise TypeError("flashinfer.decode calls xqa differently in this version")
            q, lengths, scratch, kv_heads = args[0], args[4], args[6], int(args[8])
            tokens = int(kwargs.get("q_seq_len", 1) or 1)
            batch = int(lengths.shape[0] if kwargs.get("q_cu_seq_lens") is not None else q.shape[0])
            key = (batch, tokens, kv_heads, q.shape[-2], int(kwargs["sm_count"]), scratch.numel())
            if key not in decided:
                decided[key] = _sm_count_for(rule, key[4], batch, kv_heads, int(q.shape[-2]), tokens,
                                             scratch.numel() * scratch.element_size())
            options = {**kwargs, "sm_count": decided[key]}
        except Exception as error:
            if type(error).__name__ not in _logged:
                _logged.add(type(error).__name__)
                _log(f"NOT APPLIED ({type(error).__name__}: {error}); FlashInfer's own rule is used")
            options = kwargs
        return original(*args, **options)

    xqa.__llmopt_rule__ = rule
    return xqa


def patch_module(decode, rule=None):
    """Wraps flashinfer.decode.xqa once."""
    rule = parse_rule() if rule is None else rule
    current = getattr(decode, "xqa", None)
    if rule is None or hasattr(current, "__llmopt_rule__"):
        return False
    if current is None:
        _log("NOT APPLIED: flashinfer.decode has no xqa in this version")
        return False
    decode.xqa = _wrap(current, rule)
    _log(f"active in process {os.getpid()}: {rule[0]} {rule[1]}")
    return True
