"""
Builds the load test's requests: your prompts plus image requests, in the mix of configs/application.yaml.

  python stages/12_load/make_requests.py

Uses the candidates of stage 2 and the questions generated for them. The order keeps the mix in every first N requests,
since each load point sends the first N. No prompt should repeat: a repeated prompt is served from the prefix cache and
looks faster than real traffic. The script says so if you have too few.
Writes <data>/load_requests.jsonl.
"""

import argparse
import collections

from llmopt import config
from llmopt.data import allocate, rng, shared_instructions, with_question


def question_text(row, questions):
    """An image candidate's messages, or None if its question was not generated."""
    if not row.get("ask"):
        return row["messages"]
    return with_question(row, questions[row["id"]]) if row["id"] in questions else None


def with_instructions(messages, instructions):
    """The instructions, then the request, in one user message."""
    content = messages[-1]["content"]
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    return [{"role": "user", "content": [{"type": "text", "text": instructions}, *parts]}] if instructions else messages


def interleave(groups, shares):
    """One list in which every beginning holds the groups in about these shares."""
    out, used = [], collections.Counter()
    for position in range(1, sum(len(g) for g in groups.values()) + 1):
        open_groups = [g for g in groups if used[g] < len(groups[g])]
        group = max(open_groups, key=lambda g: shares[g] * position - used[g])
        out.append(groups[group][used[group]])
        used[group] += 1
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--requests", type=int)
    args = parser.parse_args()
    data, application = config.path("data"), config.load_config("application.yaml")
    plan = application["load_test"]
    total, shares, seed = args.requests or plan["requests"], {}, config.load_config("data.yaml")["seed"]
    file = data / "generated" / "questions.jsonl"
    questions = {r["id"]: r["question"] for r in config.read_jsonl(file)} if file.exists() else {}
    own = config.read_jsonl(data / "candidates" / "application.jsonl")
    instructions = shared_instructions([r["messages"] for r in own])
    for stratum, share in plan["mix"].items():
        if stratum == "application":
            kinds = {k: v["share"] for k, v in application["requests"].items() if any(r.get("kind") == k for r in own)}
            for kind, part in (kinds or {"application": 1.0}).items():
                shares[kind] = share * part / (sum(kinds.values()) or 1.0)
        else:
            shares[stratum] = share
    groups = {}
    for group, count in allocate(total, shares).items():
        if group in plan["mix"] and group != "application":
            rows = [{"messages": with_instructions(m, instructions)} for r in
                    config.read_jsonl(data / "candidates" / f"{group}.jsonl") if (m := question_text(r, questions))]
        else:
            rows = [{"messages": r["messages"], **({"tools": r["tools"]} if r.get("tools") else {})}
                    for r in own if r.get("kind", "application") == group or group == "application"]
        if not rows:
            raise SystemExit(f"no prompts for {group}: run stage 2 first, or change load_test.mix")
        rng(seed, "load", group).shuffle(rows)
        if len(rows) < count:
            print(f"WARNING {group}: {len(rows)} prompts for {count} requests. They repeat, and repeated prompts hit the "
                  "prefix cache")
        groups[group] = [{"kind": group, **rows[i % len(rows)]} for i in range(count)]
    config.write_jsonl(data / "load_requests.jsonl", interleave(groups, shares))
    print(f"{total} requests: " + ", ".join(f"{g} {len(r)}" for g, r in groups.items())
          + f"; {len(instructions):,} characters of shared instructions")


if __name__ == "__main__":
    main()
