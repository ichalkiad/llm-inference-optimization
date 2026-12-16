"""Benchmark runs as tables: one 0/1 score per item and run."""

import csv
import statistics

from llmopt import config


def runs_from_folders(names):
    """{task: {item: {run: 0/1}}} from <results>/eval/<run>/<task>.jsonl."""
    table = {}
    for name in names:
        files = sorted((config.path("results") / "eval" / name).glob("*.jsonl"))
        if not files:
            raise SystemExit(f"no results for run {name}")
        for file in files:
            for row in config.read_jsonl(file):
                table.setdefault(file.stem, {}).setdefault(row["id"], {})[name] = row["correct"]
    return table


def runs_from_csv(file, names):
    """The same from a CSV with the columns task, id and one per run (empty: no answer)."""
    table = {}
    with open(file, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            missing = [n for n in names if n not in row]
            if missing:
                raise SystemExit(f"{file} has no run {missing}")
            table.setdefault(row["task"], {})[row["id"]] = {n: int(row[n]) for n in names if row[n] != ""}
    return table


def item_scores(items, models, baselines):
    """(model's scores, baseline's scores) over the items that every run answered."""
    complete = [runs for runs in items.values() if all(n in runs for n in models + baselines)]
    return tuple([statistics.fmean(runs[n] for n in names) for runs in complete] for names in (models, baselines))
