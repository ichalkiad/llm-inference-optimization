"""
Public benchmarks as plain chat requests with simple, deterministic scorers.

  mmmu 900, mmstar 1,500, ocrbench 1,000, realworldqa 765 items: the four decision tasks (4,165 items together)
  aime24, aime25: 30 items each, reported only

The same prompt goes to both models and the same scorer reads both answers, which is what a paired comparison needs.
The absolute scores are not meant to match a leaderboard: the official harnesses use other prompts and scorers.

An item is {"id", "content" (chat content parts), "answer", "kind"}.
"""

import ast
import base64
import io
import re

LETTERS = "ABCDEFGHIJ"
CHOICE = "Think the question through, then finish with one line: Answer: <letter>"
VALUE = "Think the question through, then finish with one line: Answer: <your answer>"

DATASETS = {"mmmu": ("lmms-lab-encoder/MMMU", "data/validation-*.parquet"),
            "mmstar": ("Lin-Chen/MMStar", "mmstar.parquet"),
            "ocrbench": ("echo840/OCRBench", "data/test-*.parquet"),
            "realworldqa": ("lmms-lab-encoder/RealWorldQA", "data/test-*.parquet"),
            "aime24": ("math-ai/aime24", "test-*.parquet"),
            "aime25": ("math-ai/aime25", "*.jsonl")}


# --- items ------------------------------------------------------------------------------------------------------------

def text(value):
    return {"type": "text", "text": value}


def picture(image):
    """An image content part. image: PIL image, bytes, or a datasets row {"bytes", "path"}."""
    from PIL import Image
    if isinstance(image, dict):
        image = image["bytes"]
    if isinstance(image, bytes):
        image = Image.open(io.BytesIO(image))
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="PNG")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                               + base64.b64encode(buffer.getvalue()).decode()}}


def interleave(question, images):
    """Splits "... <image 2> ..." into text and image parts. images: {number: image}."""
    parts, used = [], set()
    for piece in re.split(r"(<image \d+>)", question):
        match = re.fullmatch(r"<image (\d+)>", piece)
        if match and images.get(int(match[1])) is not None:
            parts.append(picture(images[int(match[1])]))
            used.add(int(match[1]))
        elif piece.strip():
            parts.append(text(piece))
    unused = [picture(image) for number, image in sorted(images.items()) if image is not None and number not in used]
    return unused + parts


def mmmu(row):
    options = ast.literal_eval(row["options"])
    images = {n: row.get(f"image_{n}") for n in range(1, 8)}
    if row["question_type"] == "multiple-choice":
        listed = "\n".join(f"{LETTERS[i]}. {option}" for i, option in enumerate(options))
        question, kind = f"{row['question']}\n\n{listed}\n\n{CHOICE}", "letter"
    else:
        question, kind = f"{row['question']}\n\n{VALUE}", "open"
    answer = row["answer"]
    if kind == "open" and answer.startswith("["):
        answer = [str(a) for a in ast.literal_eval(answer)]
    return {"id": row["id"], "content": interleave(question, images), "answer": answer, "kind": kind}


def mmstar(row):
    return {"id": f"mmstar_{row['index']}", "answer": row["answer"], "kind": "letter",
            "content": [picture(row["image"]), text(f"{row['question']}\n\n{CHOICE}")]}


def ocrbench(row, index):
    handwritten_math = row["question_type"] == "Handwritten Mathematical Expression Recognition"
    answers = row["answer"] if isinstance(row["answer"], list) else [row["answer"]]
    return {"id": f"ocrbench_{index}", "answer": answers, "kind": "contains_math" if handwritten_math else "contains",
            "content": [picture(row["image"]), text(row["question"])]}


def realworldqa(row, index):
    letters = re.search(r"^\s*B[.)]", row["question"], flags=re.M) is not None
    question = re.sub(r"\n*Please answer directly.*$", "", row["question"], flags=re.S | re.I)
    return {"id": f"realworldqa_{index}", "answer": row["answer"], "kind": "letter" if letters else "exact",
            "content": [picture(row["image"]), text(f"{question}\n\n{CHOICE if letters else VALUE}")]}


def aime(row, index, year):
    solution = str(row.get("answer") or row.get("solution"))
    return {"id": f"aime{year}_{row.get('id', index)}", "answer": re.findall(r"\d+", solution)[-1], "kind": "integer",
            "content": [text(f"{row['problem']}\n\nThe answer is an integer from 0 to 999. Reason step by step, then "
                             "finish with one line: Answer: <integer>")]}


def load(task, limit=None):
    """The items of a benchmark, in dataset order; `limit` takes that many, spread evenly, because the first ones are
    not typical (MMStar's first 20 are much harder). Images are decoded only when an item is used."""
    from datasets import Image, load_dataset
    repository, files = DATASETS[task]
    rows = load_dataset(repository, data_files=files, split="train",
                        verification_mode="no_checks")          # the dataset card lists splits that are not read here
    for name, feature in rows.features.items():
        if isinstance(feature, Image):
            rows = rows.cast_column(name, Image(decode=False))
    build = {"mmmu": lambda r, i: mmmu(r), "mmstar": lambda r, i: mmstar(r), "ocrbench": ocrbench,
             "realworldqa": realworldqa, "aime24": lambda r, i: aime(r, i, 24),
             "aime25": lambda r, i: aime(r, i, 25)}[task]
    count = min(limit or len(rows), len(rows))
    for index in (i * len(rows) // count for i in range(count)):
        yield build(rows[index], index)


# --- scorers ----------------------------------------------------------------------------------------------------------

def final_answer(response):
    """What follows the last "Answer:", else the last \\boxed{...}, else the last line."""
    marked = re.findall(r"answer\s*(?:is)?\s*[:：]\s*(.+)", response, flags=re.I)
    if marked:
        return marked[-1].strip().strip("*$ ").rstrip(".").strip()
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", response)
    if boxed:
        return boxed[-1].strip()
    lines = [line for line in response.strip().splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def number(value):
    cleaned = re.sub(r"[,$%\s]|\\[a-z]+", "", value)
    match = re.search(r"-?\d+(?:\.\d+)?(?:/\d+)?", cleaned)
    if not match:
        return None
    top, _, bottom = match[0].partition("/")
    return float(top) / float(bottom) if bottom and float(bottom) else float(top)


def normalized(value):
    return re.sub(r"[^\w.]+", " ", value.lower()).strip(" .")


def same_value(predicted, target):
    """Numbers within 1% (rounding in the reference), anything else as normalized text."""
    a, b = number(predicted), number(target)
    if re.fullmatch(r"[-$]?[\d.,/\s]+%?", target.strip()) and a is not None and b is not None:
        return abs(a - b) <= 0.01 * abs(b)
    return normalized(predicted) == normalized(target)


def score(item, response):
    """1 if the response is right, else 0. An empty response (the budget ran out while thinking) is wrong."""
    response, answer, kind = response or "", item["answer"], item["kind"]
    if kind in ("contains", "contains_math"):
        clean = (lambda s: re.sub(r"\s+", "", s)) if kind == "contains_math" else \
            (lambda s: " ".join(s.lower().split()))
        return int(any(clean(str(a)) in clean(response) for a in answer))
    predicted = final_answer(response)
    if kind == "letter":
        match = re.match(r"[\W_]*([A-J])(?![A-Za-z])", predicted) or \
            re.search(r"(?<![A-Za-z])([A-J])(?![A-Za-z])", predicted)
        return int(bool(match) and match[1] == answer.strip().upper()[:1])
    if kind == "integer":
        value = number(predicted)
        return int(value is not None and value == int(answer))
    if kind == "open":
        return int(any(same_value(predicted, a) for a in (answer if isinstance(answer, list) else [answer])))
    return int(normalized(predicted) == normalized(answer))
