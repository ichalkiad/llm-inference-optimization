"""
The datasets behind configs/data.yaml. A source is a function (random generator, **options) that yields candidates:

  {"messages": chat messages, "check": the text to filter, "source": {...}, "language": expected ISO 639-3 code or None,
   "image"?: bytes, "tools"?: [...], "ask"?: an instruction that makes the model write the question, "formulas"?: True}

In the messages an image is {"type": "image"}; stages/02_calibration_data/select_prompts.py stores its bytes and adds the
path. Revisions are pinned. Add a source by writing such a function and decorating it with @source.

Check each dataset's licence for your use (NOTICE.md lists them).
"""

import json
import re
import tarfile
import zipfile
from pathlib import Path

SOURCES = {}
ISO3 = {"en": "eng", "de": "deu", "fr": "fra", "es": "spa", "ru": "rus", "zh": "zho", "it": "ita", "pt-BR": "por",
        "ja": "jpn", "nl": "nld", "tr": "tur", "ar": "ara", "arb": "ara"}


def source(function):
    SOURCES[function.__name__] = function
    return function


def user(text):
    return [{"role": "user", "content": text}]


def user_image(text=None):
    return [{"role": "user", "content": [{"type": "image"}] + ([{"type": "text", "text": text}] if text else [])}]


def hub_rows(rng, repository, revision, files, columns=None, buffer=10_000):
    """Rows of a Hub dataset in random order, streamed: only what is used is downloaded."""
    from datasets import Image, load_dataset
    rows = load_dataset(repository, revision=revision, data_files=files, split="train", streaming=True)
    if columns:
        rows = rows.select_columns(columns)
    for name, feature in (rows.features or {}).items():
        if isinstance(feature, Image):
            rows = rows.cast_column(name, Image(decode=False))
    return rows.shuffle(seed=rng.randrange(2**31), buffer_size=buffer)


# --- text -------------------------------------------------------------------------------------------------------------

BLEND = {"chat": {"mlabonne/ultrachat_200k_sft", "HuggingFaceH4/ultrafeedback_binarized",
                  "Post-training-Data-Flywheel/AutoIF-instruct-61k",
                  "mlabonne/lmsys-arena-human-preference-55k-sharegpt"},
         "math_code": {"meta-math/MetaMathQA", "openbmb/UltraInteract_sft",
                       "HuggingFaceH4/orca-math-word-problems-200k", "theblackcat102/evol-codealpaca-v1"}}


@source
def perfectblend(rng, subsources):
    for row in hub_rows(rng, "mlabonne/open-perfectblend", "af60f3c18201652a83a93f46fcfee1b646ba3df7",
                        "data/*.parquet"):
        text = next((t["value"] for t in row["conversations"] if t["from"] in ("human", "user")), None)
        if row["source"] in BLEND[subsources] and text:
            yield {"messages": user(text), "check": text, "language": "eng", "formulas": subsources == "math_code",
                   "source": {"dataset": "mlabonne/open-perfectblend", "subsource": row["source"]}}


@source
def oasst2(rng, language):
    """First messages that passed review."""
    for row in hub_rows(rng, "OpenAssistant/oasst2", "179dd21fc55192153d94adb0e0ce8f69e222bf75", "data/train-*.parquet"):
        labels = dict(zip(row["labels"]["name"], row["labels"]["value"])) if row["labels"] else {}
        unwanted = any(labels.get(k, 0) > 0.5 for k in ("spam", "pii", "not_appropriate", "hate_speech",
                                                        "sexual_content"))
        if (row["role"] == "prompter" and row["parent_id"] is None and row["review_result"] and not row["deleted"]
                and not unwanted and ISO3.get(row["lang"], row["lang"]) == language):
            yield {"messages": user(row["text"]), "check": row["text"], "language": language,
                   "source": {"dataset": "OpenAssistant/oasst2", "message_id": row["message_id"]}}


@source
def wildchat(rng):
    for row in hub_rows(rng, "allenai/WildChat-1M", "7d6490e462285cf85d91eabea0f9a954fbddcd1f", "data/*.parquet",
                        ["conversation_hash", "conversation", "toxic", "redacted", "language"]):
        text = next((t["content"] for t in row["conversation"] if t["role"] == "user"), None)
        if row["language"] == "English" and text and not row["toxic"] and not row["redacted"]:
            yield {"messages": user(text), "check": text, "language": "eng",
                   "source": {"dataset": "allenai/WildChat-1M", "conversation": row["conversation_hash"]}}


@source
def numinamath(rng):
    for row in hub_rows(rng, "AI-MO/NuminaMath-CoT", "9d8d210c9f6a36c8f3cd84045668c9b7800ef517", "data/*.parquet"):
        if row["source"] in {"aops_forum", "cn_k12", "math", "olympiads", "gsm8k"}:
            yield {"messages": user(row["problem"]), "check": row["problem"], "language": "eng", "formulas": True,
                   "source": {"dataset": "AI-MO/NuminaMath-CoT", "subsource": row["source"]}}


@source
def openthoughts(rng, domain):
    """Problems written by people; rows whose problems were themselves generated are left out."""
    for row in hub_rows(rng, "open-thoughts/OpenThoughts-114k", "bd093c3994fd54d2390985b66988ddf282a55eb6",
                        "metadata/*.parquet", ["problem", "domain", "source"], buffer=2_000):
        if row["domain"] == domain and row["source"] in {"numina_math", "taco", "code_contests", "apps", "codeforces",
                                                         "riddle_sense"}:
            yield {"messages": user(row["problem"]), "check": row["problem"], "language": "eng", "formulas": True,
                   "source": {"dataset": "open-thoughts/OpenThoughts-114k", "subsource": row["source"]}}


@source
def opencodereasoning(rng):
    """Only rows whose own licence is permissive; one row per problem (the duplicate filter)."""
    permissive = {"mit", "apache-2.0", "cc-by-4.0", "bsd", "bsd-3-clause", "bsd-2-clause", "cc0-1.0", "cc0"}
    for row in hub_rows(rng, "nvidia/OpenCodeReasoning", "20a1ca19c0d050fe9057fc08339d6b370ec1c67a",
                        "split_0/*.parquet", ["id", "input", "license"], buffer=2_000):
        if (row["license"] or "").lower() in permissive:
            yield {"messages": user(row["input"]), "check": row["input"], "language": "eng", "formulas": True,
                   "source": {"dataset": "nvidia/OpenCodeReasoning", "id": row["id"], "license": row["license"]}}


@source
def aya(rng, language):
    for row in hub_rows(rng, "CohereLabs/aya_dataset", "f9ea04583f02a8f86404ff6c58bf75fe637df8a2",
                        "data/train-*.parquet", buffer=200_000):
        if (row["annotation_type"] == "original-annotations"
                and ISO3.get(row["language_code"], row["language_code"]) == language):
            yield {"messages": user(row["inputs"]), "check": row["inputs"], "language": language,
                   "source": {"dataset": "CohereLabs/aya_dataset", "language": row["language"]}}


@source
def books(rng, min_tokens, max_tokens, count_tokens, index):
    """Paragraph-aligned chunks of Project Gutenberg books (PG-19), without their front matter. A book that overlaps
    an evaluation anywhere is dropped as a whole. The model writes the question."""
    import requests
    from huggingface_hub import hf_hub_download
    listing = hf_hub_download("deepmind/pg19", "data/train_files.txt", repo_type="dataset",
                              revision="4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b")
    with open(listing, encoding="utf-8") as handle:
        paths = handle.read().split()
    rng.shuffle(paths)
    for path in paths:
        answer = requests.get(f"https://storage.googleapis.com/deepmind-gutenberg/{path}", timeout=120)
        answer.raise_for_status()
        text = answer.content.decode("utf-8", errors="replace").replace("\r\n", "\n")
        if index.text_hits(text):
            continue
        paragraphs = [p for p in text.split("\n\n") if p.strip()]
        paragraphs = paragraphs[len(paragraphs) // 10:]
        sizes, target = [count_tokens(p) for p in paragraphs], rng.randint(min_tokens, max_tokens)
        if sum(sizes) < target:
            continue
        tails, remaining = [], sum(sizes)
        for start, size in enumerate(sizes):
            if remaining >= target:
                tails.append(start)
            remaining -= size
        start = end = rng.choice(tails)
        length = 0
        while end < len(sizes) and length < target and length + sizes[end] <= max_tokens:
            length, end = length + sizes[end], end + 1
        chunk = "\n\n".join(paragraphs[start:end])
        visible = re.sub(r"\s", "", chunk)
        if length >= min_tokens and sum(map(str.isalpha, visible)) >= 0.7 * len(visible):
            yield {"messages": user(chunk), "check": chunk, "language": "eng",
                   "source": {"dataset": "deepmind/pg19", "book": path},
                   "ask": "Read the text below and write one question about it that a reader would want answered and "
                          "that can be answered from the text. At least 8 words. Reply with the question only."}


# --- images -----------------------------------------------------------------------------------------------------------

@source
def doclaynet(rng, category):
    """Real PDF pages, read one by one from the remote archive. The model writes the question."""
    import fsspec
    url = ("https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-doclaynet/1.0.0/DocLayNet_core.zip")
    with fsspec.open(url, "rb", block_size=1 << 20) as remote, zipfile.ZipFile(remote) as archive:
        pages = [p for part in ("val", "test") for p in json.loads(archive.read(f"COCO/{part}.json"))["images"]
                 if p.get("doc_category") == category]
        rng.shuffle(pages)
        for page in pages:
            yield {"messages": user_image(), "check": "", "image": archive.read("PNG/" + page["file_name"]),
                   "source": {"dataset": "docling-project/DocLayNet", "file": page["file_name"]},
                   "ask": "Write one question a user could ask about this document page: about a detail, a value, or "
                          "what the page says or is for. At least 6 words, in English. Reply with the question only."}


ARITHMETIC = re.compile(r"\b(total|sum|average|mean|difference|differ|increase|decrease|percent|percentage|ratio|"
                        r"how (?:many|much) more|how many times|times as|combined|calculate|compute|growth|change)\b",
                        re.I)
ORDER = re.compile(r"\b(how many|first|last|before|after|next|path|sequence|order|steps?|between|precede|follow)", re.I)


@source
def cosyn(rng, config, question):
    """Rendered charts, tables, documents and problems. question: "reading" (look something up) or "reasoning"."""
    reasoning = re.compile(f"{ARITHMETIC.pattern}|{ORDER.pattern}", re.I) if config == "diagram" else ARITHMETIC
    for row in hub_rows(rng, "allenai/CoSyn-400K", "86e46e1fd5e754d056169f0fb38f06c6997ff7de", f"{config}/*.parquet",
                        ["id", "image", "qa_pairs"], buffer=200):
        questions = list((row["qa_pairs"] or {}).get("question") or [])
        rng.shuffle(questions)
        if config not in ("graphic", "math"):          # those two are problems: any question needs reasoning
            questions = [q for q in questions if bool(reasoning.search(q)) == (question == "reasoning")]
        if questions:
            yield {"messages": user_image(questions[0]), "check": questions[0], "language": "eng", "formulas": True,
                   "image": row["image"]["bytes"],
                   "source": {"dataset": "allenai/CoSyn-400K", "config": config, "id": row["id"]}}


@source
def docci(rng, task, wanted=400):
    """Photos with detailed human descriptions. The 7.6 GB archive is streamed once; only the selected photos are
    kept in memory. task: "describe", or the model writes a "question" or a "counting" question."""
    import requests
    base = "https://storage.googleapis.com/docci/data/"
    lines = requests.get(base + "docci_descriptions.jsonlines", timeout=300)
    lines.raise_for_status()
    rows = [json.loads(line) for line in lines.text.splitlines()]
    tasks = ("describe", "question", "counting")
    rows = sorted((r for r in rows if r["split"] == "train"), key=lambda r: r["example_id"])
    rows = rows[tasks.index(task)::len(tasks)]          # the three tasks never share a photo
    rng.shuffle(rows)
    selected = {r["image_file"]: r for r in rows[:wanted]}
    with requests.get(base + "docci_images.tar.gz", stream=True, timeout=300) as answer:
        answer.raise_for_status()
        with tarfile.open(fileobj=answer.raw, mode="r|gz") as archive:
            for member in archive:
                row = selected.pop(member.name.rsplit("/", 1)[-1], None)
                if row is None:
                    continue
                item = {"image": archive.extractfile(member).read(), "check": "",
                        "source": {"dataset": "google/docci", "id": row["example_id"]}}
                if task == "describe":
                    yield {**item, "messages": user_image("Describe this image in detail.")}
                elif task == "question":
                    yield {**item, "messages": user_image(),
                           "ask": "Write one specific question about this photo that can be answered by looking at it. "
                                  "At least 6 words, in English. Reply with the question only."}
                else:
                    yield {**item, "messages": user_image(),
                           "ask": f"Here is a detailed description of the photo:\n{row['description']}\n\nWrite one "
                                  "question about the photo that requires counting objects or reasoning about where "
                                  "things are relative to each other, and that can be answered from the photo. At least "
                                  "6 words, in English. Reply with the question only."}
                if not selected:
                    return


# --- tools ------------------------------------------------------------------------------------------------------------

def function_schema(tool):
    """xLAM's tool description as an OpenAI function; parameters without a default are required."""
    names = (("int", "integer"), ("float", "number"), ("double", "number"), ("number", "number"), ("bool", "boolean"),
             ("list", "array"), ("array", "array"), ("tuple", "array"), ("set", "array"), ("dict", "object"),
             ("object", "object"))
    properties, required = {}, []
    for name, spec in (tool.get("parameters") or {}).items():
        declared = str(spec.get("type", "str")).lower()
        properties[name] = {"type": next((json_type for prefix, json_type in names if declared.startswith(prefix)),
                                         "string"), "description": spec.get("description", "")}
        if "optional" not in declared and "default" not in spec:
            required.append(name)
    return {"type": "function", "function": {
        "name": tool["name"], "description": tool.get("description", ""),
        "parameters": {"type": "object", "properties": properties, "required": required}}}


@source
def xlam(rng, unrelated_prompt=False):
    """A request and the tools that serve it; unrelated_prompt: the same tools, but a chat prompt that needs none."""
    chats = wildchat(rng) if unrelated_prompt else None
    for row in hub_rows(rng, "Salesforce/xlam-function-calling-60k", "26d14ebfe18b1f7b524bd39b404b50af5dc97866",
                        "*.json"):
        tools = [function_schema(t) for t in json.loads(row["tools"])]
        if 1 <= len(tools) <= 8:
            text = next(chats)["check"] if chats else row["query"]
            yield {"messages": user(text), "check": text, "tools": tools, "language": "eng",
                   "source": {"dataset": "Salesforce/xlam-function-calling-60k", "id": row["id"]}}


@source
def hermes(rng):
    """A conversation up to its first tool results: the model writes the reply to them."""
    for row in hub_rows(rng, "NousResearch/hermes-function-calling-v1", "dae3e1d28cfbcf4b915c04ea1e072030529b4bda",
                        "func-calling.json"):
        turns = [t for t in row["conversations"] if t["from"] != "system"]
        if [t["from"] for t in turns[:3]] != ["human", "gpt", "tool"]:
            continue
        try:
            calls = [json.loads(c) for c in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", turns[1]["value"],
                                                       re.S)]
            tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        except json.JSONDecodeError:
            continue
        results = re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", turns[2]["value"], re.S)
        if not calls or len(calls) != len(results):
            continue
        text = turns[0]["value"]
        messages = user(text) + [{"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call_{i}", "type": "function", "function": {
                "name": c["name"], "arguments": json.dumps(c.get("arguments", {}), ensure_ascii=False)}}
            for i, c in enumerate(calls)]}]
        messages += [{"role": "tool", "tool_call_id": f"call_{i}", "content": r} for i, r in enumerate(results)]
        yield {"messages": messages, "check": text, "tools": tools, "language": "eng",
               "source": {"dataset": "NousResearch/hermes-function-calling-v1", "id": row["id"]}}


# --- your application ---------------------------------------------------------------------------------------------------

@source
def application(rng, file):
    """Your own prompts, one JSON object per line (examples/application/README.md). No filter runs on them: what they
    contain is yours to check before you use them. An image is {"type": "image", "image": <path next to the file>}."""
    folder = Path(file).parent
    with open(file, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rng.shuffle(rows)
    for number, row in enumerate(rows):
        messages = row.get("messages") or user(row["prompt"])
        parts = [p for m in messages if isinstance(m["content"], list) for p in m["content"] if p["type"] == "image"]
        if len(parts) > 1:
            raise SystemExit(f"{file}, prompt {row.get('id', number)}: this pipeline handles one image per prompt")
        image = (folder / parts[0].pop("image")).read_bytes() if parts else None
        yield {"messages": messages, "check": "", "image": image, "tools": row.get("tools"), "kind": row.get("kind"),
               "prefix_id": row.get("prefix_id", "application"),
               "source": {"dataset": "application", "row": row.get("id", number)}}
