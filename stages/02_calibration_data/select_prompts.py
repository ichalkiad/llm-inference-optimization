"""
Draws candidate prompts and images for every stratum of configs/data.yaml, and filters them.

  python stages/02_calibration_data/select_prompts.py [--strata chat reasoning ...]

More candidates are drawn than needed ("oversample"), because some generations fail later. Every candidate passes the
same filters in the same order (llmopt/data/filters.py): junk, length, personal data, language, overlap with an
evaluation set, token count, duplicates. Datasets are streamed, so only what is read is downloaded; the photo archive
(7.6 GB) is streamed once per task. CPU only; needs the network.

Your own prompts (the "application" stratum) are not filtered or oversampled. If the file has fewer prompts than the
calibration and scoring sets need, they are split between the two in proportion; what is left over goes to a third
split, "lengths", which only measures how long the answers are.

Writes <data>/candidates/<stratum>.jsonl and the images. Strata that are already there are skipped.
"""

import argparse
import copy
import itertools
import json

from llmopt import config
from llmopt.data import allocate, rng
from llmopt.data.filters import EvaluationIndex, Screen
from llmopt.data.sources import SOURCES


class Counter:
    """Prompt tokens as the server will count them."""

    def __init__(self):
        from transformers import AutoConfig, AutoTokenizer
        path = str(config.model_path(weights=False))
        self.tokenizer, vision = AutoTokenizer.from_pretrained(path), AutoConfig.from_pretrained(path).vision_config
        self.pixels_per_token = (vision.patch_size * vision.spatial_merge_size) ** 2

    def text(self, value):
        return len(self.tokenizer(value, add_special_tokens=False)["input_ids"])

    def messages(self, messages, tools=None):
        messages = copy.deepcopy(messages)
        for call in (c for m in messages for c in m.get("tool_calls", [])):     # text for the server, which parses it;
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])     # the template takes a mapping
        return self.text(self.tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                                                            tokenize=False))

    def image(self, width, height):
        return round(width * height / self.pixels_per_token)


def streams(entries, seed, stratum, extra):
    """[(group, share, candidate iterator)]: one per source, or one per value of its "each" option."""
    for number, entry in enumerate(entries):
        name, options = entry["source"], dict(entry.get("options", {}))
        (option, values), = entry.get("each", {None: {None: 1}}).items()
        for value, weight in values.items():
            group = f"{name}/{value}" if option else name if number == 0 else f"{name}/{number}"
            settings = {**options, **({option: value} if option else {}), **extra.get(name, {})}
            share = entry["share"] * weight / sum(values.values())
            yield group, share, SOURCES[name](rng(seed, stratum, group), **settings)


def store_image(candidate, stratum, name, data):
    """Saves the image bytes unchanged and puts the path into the message."""
    image = candidate.pop("image", None)
    if image is None:
        return
    suffix = ".png" if image[:4] == b"\x89PNG" else ".jpg"
    file = data / "images" / stratum / f"{name}{suffix}"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(image)
    part = next(p for m in candidate["messages"] if isinstance(m["content"], list) for p in m["content"]
                if p["type"] == "image")
    part["image"] = str(file.relative_to(data))
    candidate["image"] = {"path": part["image"]}


def application_split(total, spec):
    """How many of the user's prompts go to each split."""
    wanted = spec["calib"] + spec["score"]
    if total >= wanted:
        return {"calib": spec["calib"], "score": spec["score"], "lengths": total - wanted}
    return allocate(total, {"calib": spec["calib"], "score": spec["score"]})


def build(stratum, spec, plan, screen, extra, data):
    rows = []
    if stratum == "application":
        candidates = list(SOURCES["application"](rng(plan["seed"], stratum), **extra["application"]))
        chosen = iter(candidates)
        for split, count in application_split(len(candidates), spec).items():
            rows += [{"split": split, "group": c.get("kind") or "application", **c}
                     for c in itertools.islice(chosen, count)]
    else:
        wanted = {s: plan["oversample"] * spec[s] for s in ("calib", "score")}
        items = list(streams(spec["sources"], plan["seed"], stratum, extra))
        shares = {group: share for group, share, _ in items}
        counts = {split: allocate(n, shares) for split, n in wanted.items()}
        limit = None if stratum == "long_context" else plan["max_prompt_tokens"]
        for group, _, candidates in items:
            accepted = (c for c in candidates if screen.accepts({**c, "group": group}, limit))
            for split in ("calib", "score"):
                got = [{"split": split, "group": group, **c}
                       for c in itertools.islice(accepted, counts[split][group])]
                if len(got) < counts[split][group]:
                    print(f"   SHORT: {stratum} {group} {split}: {len(got)} of {counts[split][group]}", flush=True)
                rows += got
    for number, row in enumerate(rows):
        row["id"], row["stratum"] = f"{stratum}-{row['split']}-{number:04d}", stratum
        store_image(row, stratum, row["id"], data)
        for key in ("check", "formulas", "language"):
            row.pop(key, None)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strata", nargs="*")
    args = parser.parse_args()
    plan, data = config.load_config("data.yaml"), config.path("data")
    application = config.home() / config.load_config("application.yaml")["prompts"]
    todo = [s for s in (args.strata or plan["strata"]) if not (data / "candidates" / f"{s}.jsonl").exists()]
    extra, screen = {"application": {"file": application}}, None
    if set(todo) - {"application"}:
        counter, index = Counter(), EvaluationIndex(data / "evaluation_index")
        screen = Screen(index, counter.messages, counter.image)
        extra["books"] = {"count_tokens": counter.text, "index": index}
    for stratum in todo:
        rows = build(stratum, plan["strata"][stratum], plan, screen, extra, data)
        config.write_jsonl(data / "candidates" / f"{stratum}.jsonl", rows)
        print(f"{stratum}: {len(rows)} candidates", flush=True)
        if screen:
            for (group, reason), count in sorted(screen.dropped.items()):
                print(f"   {group}: {count} dropped, {reason}")
            screen.dropped.clear()
    config.write_record(data / "candidates", "select_prompts")


if __name__ == "__main__":
    main()
