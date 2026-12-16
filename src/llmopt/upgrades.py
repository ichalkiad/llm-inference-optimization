"""
Measures sets of upgraded units against a fixed quantized baseline (stages/07_upgrade_database).

A pass over every scoring record keeps the hidden states entering layers 0, 8, 16, ... in host memory. A set whose
lowest layer is 37 then starts from the states entering layer 32, so each measurement costs only the layers above it.
"""

import collections
import json
import random
import time

import torch

from llmopt.fq import metrics, upgrade
from llmopt.scoring import load_reference, score_positions, weighted_mean


def tokens(record):
    return len(record["prompt_token_ids"]) + len(record["output_token_ids"])


def stratified_subset(records, fraction, seed=0, minimum=8):
    """Per stratum, records in a fixed random order until `fraction` of its tokens, and at least `minimum` records."""
    rng, by_stratum, chosen = random.Random(seed), collections.defaultdict(list), []
    for record in records:
        by_stratum[record["stratum"]].append(record)
    for stratum in sorted(by_stratum):
        rows = sorted(by_stratum[stratum], key=lambda r: r["id"])
        rng.shuffle(rows)
        budget, used, kept = fraction * sum(map(tokens, rows)), 0, 0
        for record in rows:
            if used >= budget and kept >= minimum:
                break
            chosen.append(record)
            used, kept = used + tokens(record), kept + 1
    return chosen


class UpgradeMeter:
    """The baseline's score, and the score of any set of units switched to other formats on top of it."""

    def __init__(self, baseline, sequences, records, references, weights, every=8):
        self.baseline, self.model, self.records, self.weights = baseline, baseline.model, records, weights
        self.references = {r["id"]: load_reference(references, r["id"]) for r in records}
        self.layers = len(self.model.model.language_model.layers)
        self.boundaries = list(range(0, self.layers, every))
        device, self.cache, scores = next(self.model.parameters()).device, {}, {}
        for k, record in enumerate(records):
            batch, _, _ = sequences.inputs(record, device)
            hidden, self.cache[record["id"]] = upgrade.capture(self.model, batch, self.boundaries)
            scores[record["id"]] = self._score(hidden, record)
            if k == 0:              # otherwise the differences between units would carry run-to-run noise
                for b in self.boundaries:
                    if not torch.equal(upgrade.resume(self.model, self.cache[record["id"]], b), hidden):
                        raise SystemExit(f"resuming from layer {b} does not reproduce the full forward bit for bit")
        self.base = self._summarize(scores)

    def _score(self, hidden, record):
        reference = self.references[record["id"]]
        return score_positions(self.model, hidden, reference["positions"].long(), reference)

    def _summarize(self, scores):
        kl_by, flip_by = collections.defaultdict(list), collections.defaultdict(list)
        for record in self.records:
            kl, flip = scores[record["id"]]
            kl_by[record["stratum"]].append(kl)
            flip_by[record["stratum"]].append(flip)
        strata = metrics.summarize(kl_by, flip_by)
        return {"weighted_mean_kl": weighted_mean(strata, self.weights), "strata": strata,
                "record_mean_kl": {i: float(kl.float().mean()) for i, (kl, _) in scores.items()}}

    def boundary(self, units):
        layers = [self.baseline.units[u]["layer_idx"] for u in units]
        lowest = min((self.layers - 1 if layer is None else layer for layer in layers), default=self.layers - 1)
        return upgrade.boundary_for(lowest, self.boundaries)

    def measure(self, units):
        """units: {unit id: scheme}, switched together. delta_kl is the KL the set removes (positive: better)."""
        started, boundary = time.time(), self.boundary(units)
        if units:
            self.baseline.switch(dict(units))
        try:
            scores = {r["id"]: self._score(upgrade.resume(self.model, self.cache[r["id"]], boundary), r)
                      for r in self.records}
        finally:
            self.baseline.revert()
        result = self._summarize(scores)
        return {**result, "delta_kl": self.base["weighted_mean_kl"] - result["weighted_mean_kl"],
                "delta_by_stratum": {s: self.base["strata"][s]["mean"] - v["mean"]
                                     for s, v in result["strata"].items()},
                "seconds": round(time.time() - started, 1)}


class Rows:
    """A jsonl file of results that grows while a run goes on; a rerun finds what is already there."""

    def __init__(self, file):
        self.file = file
        file.parent.mkdir(parents=True, exist_ok=True)
        self.rows = [json.loads(line) for line in open(file, encoding="utf-8")] if file.exists() else []

    def add(self, row):
        self.rows.append(row)
        with open(self.file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
