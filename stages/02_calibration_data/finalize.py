"""
Turns candidates and responses into the calibration and scoring records every later stage reads.

  python stages/02_calibration_data/finalize.py

Drops failed, empty and looping generations, then keeps each stratum's quota in the source mix of its candidates. Where
records share a long prompt prefix (the instructions of an application), its length is stored with them, so that
calibration statistics can count it once. Prints the output lengths of the application's requests: copy them into
configs/application.yaml. Writes <data>/calib/<stratum>.jsonl and <data>/score/<stratum>.jsonl.
"""

import argparse
import collections
import os

from llmopt import config
from llmopt.data import allocate, rng
from llmopt.data.filters import looping
from llmopt.stats import percentile

MIN_PREFIX = 512          # shorter shared beginnings (the chat template's first lines) are left alone


def problem(response, max_total):
    if response is None:
        return "no response"
    if not response["output_token_ids"] or not (response["text"].strip() or response["reasoning"].strip()):
        return "empty"
    if response["finish_reason"] == "length" and looping(response["output_token_ids"]):
        return "stuck in a loop"
    if len(response["prompt_token_ids"]) + len(response["output_token_ids"]) > max_total:
        return "too long"
    return None


def keep(rows, quota, mix, label, seed):
    """`quota` rows in the candidates' mix of groups; groups that fall short are filled from the others."""
    groups, chosen, spare = collections.defaultdict(list), [], []
    for row in rows:
        groups[row["group"]].append(row)
    targets = allocate(quota, mix)
    for group in sorted(groups):
        rng(seed, "finalize", *label, group).shuffle(groups[group])
        chosen += groups[group][:targets.get(group, 0)]
        spare += groups[group][targets.get(group, 0):]
    rng(seed, "finalize", *label).shuffle(spare)
    return chosen + spare[:quota - len(chosen)]


def mark_prefixes(records):
    """Adds prefix_tokens: the longest beginning that all records with the same prefix_id share."""
    families = collections.defaultdict(list)
    for record in records:
        if record.get("prefix_id"):
            families[record["prefix_id"]].append(record)
    for name, family in families.items():
        length = len(os.path.commonprefix([r["prompt_token_ids"] for r in family])) if len(family) > 1 else 0
        if length >= MIN_PREFIX:
            print(f"   prefix {name}: {length:,} tokens shared by {len(family)} records")
            for record in family:
                record["prefix_tokens"] = length


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-short", action="store_true", help="accept strata below their quota")
    args = parser.parse_args()
    plan, data = config.load_config("data.yaml"), config.path("data")
    responses = {r["id"]: r for r in config.read_jsonl(data / "generated" / "responses.jsonl")}
    for stratum, spec in plan["strata"].items():
        file = data / "candidates" / f"{stratum}.jsonl"
        if not file.exists():
            print(f"{stratum}: no candidates, skipped")
            continue
        dropped, splits, mixes = collections.Counter(), collections.defaultdict(list), \
            collections.defaultdict(collections.Counter)
        for row in config.read_jsonl(file):
            mixes[row["split"]][row["group"]] += 1
            response = responses.get(row["id"])
            reason = problem(response, plan["max_total_tokens"])
            if reason:
                dropped[reason] += 1
                continue
            splits[row["split"]].append({**{k: row[k] for k in ("id", "stratum", "group", "image", "kind", "prefix_id",
                                                                "source") if row.get(k) is not None},
                                         "finish_reason": response["finish_reason"],
                                         "prompt_token_ids": response["prompt_token_ids"],
                                         "output_token_ids": response["output_token_ids"]})
        mark_prefixes([r for rows in splits.values() for r in rows])
        for split in ("calib", "score"):
            quota = spec[split] if stratum != "application" else min(spec[split], sum(mixes[split].values()))
            rows = keep(splits[split], quota, mixes[split], (stratum, split), plan["seed"]) if quota else []
            if len(rows) < quota and not args.allow_short:
                raise SystemExit(f"{stratum} {split}: {len(rows)} of {quota} records after filtering. Rerun "
                                 "generate_responses.py for failed requests, raise oversample, or pass --allow-short")
            config.write_jsonl(data / split / f"{stratum}.jsonl", rows)
            tokens = sum(len(r["prompt_token_ids"]) + len(r["output_token_ids"]) for r in rows)
            print(f"{stratum:18s} {split:5s} {len(rows):4d} records {tokens:10,d} tokens")
        if dropped:
            print(f"   dropped: {dict(dropped)}")
        if stratum == "application":
            kinds = collections.defaultdict(list)
            for row in splits["lengths"] or [r for rows in splits.values() for r in rows]:
                kinds[row.get("kind") or "all"].append(row)
            for kind, rows in kinds.items():
                lengths = [len(r["output_token_ids"]) for r in rows]
                prompt = percentile([len(r["prompt_token_ids"]) for r in rows], 50)
                print(f"   {kind}: prompt_tokens: {prompt:.0f}, output_tokens: {{p50: {percentile(lengths, 50):.0f}, "
                      f"p90: {percentile(lengths, 90):.0f}}}   ({len(rows)} answers)")
    config.write_record(data, "finalize")


if __name__ == "__main__":
    main()
