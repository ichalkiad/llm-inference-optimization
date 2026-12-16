"""Calibration, scoring and load-test data: sources, filters and small helpers."""

import base64
import copy
import hashlib
import os
import random
from pathlib import Path

from llmopt import config


def read_records(split, strata=None, limit=None, max_tokens=None, data=None):
    """Records of <data>/<split>/<stratum>.jsonl, at most `limit` per stratum."""
    folder, out = Path(data or config.path("data")) / split, []
    for file in sorted(folder.glob("*.jsonl")):
        if strata and file.stem not in strata:
            continue
        rows = config.read_jsonl(file)
        if max_tokens:
            rows = [r for r in rows if len(r["prompt_token_ids"]) + len(r["output_token_ids"]) <= max_tokens]
        out += rows[:limit] if limit else rows
    if not out:
        raise SystemExit(f"no records in {folder}: build them first (stages/02_calibration_data)")
    return out


def rng(seed, *labels):
    """A random generator for one purpose, the same on every run."""
    key = "/".join(str(x) for x in (seed, *labels))
    return random.Random(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big"))


def allocate(total, shares):
    """Whole numbers that sum to `total`, in proportion to the shares (largest remainder)."""
    raw = {k: total * v / sum(shares.values()) for k, v in shares.items()}
    counts = {k: int(v) for k, v in raw.items()}
    for k in sorted(raw, key=lambda k: raw[k] - counts[k], reverse=True)[:total - sum(counts.values())]:
        counts[k] += 1
    return counts


def inline_images(messages, folder):
    """Stored messages as a server takes them: image files become data URLs."""
    messages = copy.deepcopy(messages)
    for message in messages:
        if isinstance(message["content"], list):
            for i, part in enumerate(message["content"]):
                if part["type"] == "image":
                    file = Path(folder) / part["image"]
                    mime = "image/png" if file.suffix == ".png" else "image/jpeg"
                    url = f"data:{mime};base64,{base64.b64encode(file.read_bytes()).decode()}"
                    message["content"][i] = {"type": "image_url", "image_url": {"url": url}}
    return messages


def with_question(row, question):
    """A candidate's messages with a generated question appended."""
    messages = copy.deepcopy(row["messages"])
    content = messages[-1]["content"]
    messages[-1]["content"] = (content + [{"type": "text", "text": question}] if isinstance(content, list)
                               else f"{content}\n\n{question}")
    return messages


def shared_instructions(conversations, minimum=2000):
    """The text that all conversations begin with, cut at the last line break; "" if shorter than `minimum` characters."""
    texts = [m[0]["content"] for m in conversations if isinstance(m[0]["content"], str)]
    common = os.path.commonprefix(texts) if len(texts) > 1 else ""
    common = common[:common.rfind("\n") + 1]
    return common if len(common) >= minimum else ""
