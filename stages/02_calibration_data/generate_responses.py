"""
Lets the BF16 model answer every candidate prompt, and first write the questions that some images and book chunks lack.

  python -m llmopt.serving.launch --model bf16 --profile evaluation --max-model-len 34816      in another terminal
  python stages/02_calibration_data/generate_responses.py

Serve the BF16 model, not a quantized one: calibration and scoring use the model's own text. Responses are greedy with
thinking on; questions are sampled, without thinking, and checked (length, language, personal data, evaluation overlap).
The exact token ids are stored. Writes <data>/generated/{questions,responses}.jsonl and resumes where it stopped.
"""

import argparse
import asyncio
import json

from llmopt import config
from llmopt.data import inline_images, with_question
from llmopt.data.filters import EvaluationIndex, Language, personal_or_secret, word_count
from llmopt.eval.client import client, complete, run_all, served_model

ATTEMPTS = 3


def asking(row):
    """The messages that make the model write the question."""
    content = row["messages"][-1]["content"]
    if isinstance(content, list):
        return [{"role": "user", "content": content + [{"type": "text", "text": row["ask"]}]}]
    return [{"role": "user", "content": f"{row['ask']}\n\n{content}"}]


async def write_questions(http, model, rows, args, data):
    file = data / "generated" / "questions.jsonl"
    questions = {r["id"]: r["question"] for r in config.read_jsonl(file)} if file.exists() else {}
    pending = [r for r in rows if r.get("ask") and r["id"] not in questions]
    language, index = (Language(), EvaluationIndex(data / "evaluation_index")) if pending else (None, None)
    for attempt in range(ATTEMPTS):
        payloads = [lambda row=row: {
            "model": model, "messages": inline_images(asking(row), data), "max_completion_tokens": 200,
            "temperature": 1.0, "top_p": 0.95, "seed": attempt, "chat_template_kwargs": {"enable_thinking": False}}
            for row in pending]
        results, again = await run_all(http, payloads, args.concurrency, send=complete), []
        for row, result in zip(pending, results):
            lines = [line.strip() for line in result.get("text", "").splitlines() if line.strip()]
            question = lines[0].strip('"*') if lines else ""
            good = (6 <= word_count(question) <= 80 and language(question) == "eng"
                    and not personal_or_secret(question) and not index.text_hits(question))
            if good:
                questions[row["id"]] = question
            else:
                again.append(row)
        pending = again
    config.write_jsonl(file, [{"id": i, "question": q} for i, q in questions.items()])
    print(f"questions: {len(questions)} written, {len(pending)} candidates without a usable one", flush=True)
    return questions


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=48)
    args = parser.parse_args()
    plan, application, data = config.load_config("data.yaml"), config.load_config("application.yaml"), \
        config.path("data")
    rows = [r for s in plan["strata"] if (data / "candidates" / f"{s}.jsonl").exists()
            for r in config.read_jsonl(data / "candidates" / f"{s}.jsonl")]
    if not rows:
        raise SystemExit("no candidates: run select_prompts.py first")
    (data / "generated").mkdir(parents=True, exist_ok=True)
    async with client(args.url, args.concurrency) as http:
        model = await served_model(http)
        questions = await write_questions(http, model, rows, args, data)
        file = data / "generated" / "responses.jsonl"
        done = {r["id"] for r in config.read_jsonl(file)} if file.exists() else set()
        todo = [r for r in rows if r["id"] not in done and (not r.get("ask") or r["id"] in questions)]

        def payload(row):
            messages = with_question(row, questions[row["id"]]) if row.get("ask") else row["messages"]
            body = {"model": model, "messages": inline_images(messages, data), "temperature": 0.0}
            if row["stratum"] == "application":
                body.update(application["sampling"])       # no limit: the answer may use the rest of the context
            else:
                body["max_completion_tokens"] = plan["response_tokens"].get(row["stratum"],
                                                                            plan["response_tokens"]["default"])
            if row.get("tools"):                           # the tools stay in the prompt, calls come back as text
                body.update(tools=row["tools"], tool_choice="none")
            return body
        finished = 0
        with open(file, "a", encoding="utf-8") as handle:
            def store(i, result):
                nonlocal finished
                finished += 1
                if "error" in result:
                    print(f"   {todo[i]['id']}: {result['error']}", flush=True)
                    return
                handle.write(json.dumps({"id": todo[i]["id"], **result}, ensure_ascii=False) + "\n")
                handle.flush()
                if finished % 50 == 0:
                    print(f"   {finished}/{len(todo)} responses", flush=True)
            await run_all(http, [lambda row=row: payload(row) for row in todo], args.concurrency, store, complete)
    config.write_record(data / "generated", "generate_responses", model=model)


if __name__ == "__main__":
    asyncio.run(main())
