"""The gate, the cost model and the allocation on the tables in reference/: the tutorial's own numbers."""

import pytest
import yaml

from conftest import REPOSITORY
from llmopt import config, latency
from llmopt.fq.units import base_units
from llmopt.stats import holm, mcnemar_exact_p, paired_difference

RUNS = REPOSITORY / "reference" / "benchmark_runs.csv"


def pooled(stage, model, baseline="BF16"):
    gate = stage("01_evaluation/gate.py")
    sides = [f"{model}_run{i}" for i in range(1, 5)], [f"{baseline}_run{i}" for i in range(1, 5)]
    table, scores = gate.runs_from_csv(RUNS, sides[0] + sides[1]), ([], [])
    for items in table.values():
        for side, values in zip(scores, gate.item_scores(items, *sides)):
            side.extend(values)
    return paired_difference(*scores)


@pytest.mark.parametrize("model, expected", [("RC1", (-0.43, -0.88, 0.02)), ("B_star", (-0.82, -1.26, -0.37))])
def test_gate_gives_the_published_intervals(stage, model, expected):
    result = pooled(stage, model)
    assert result["n"] == 4165
    assert (result["delta_pp"], result["low_pp"], result["high_pp"]) == pytest.approx(expected, abs=0.006)


def test_small_statistics():
    assert mcnemar_exact_p(0, 0) == 1.0 and mcnemar_exact_p(0, 10) == pytest.approx(2 / 1024)
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_allocation_gives_the_published_recipe(stage):
    allocate = stage("08_allocation/allocate.py")
    reference, application = REPOSITORY / "reference", config.load_config("application.yaml")
    costs = latency.CostModel(reference / "layer_timings.csv", application)
    costs.variant = "fp8_block"
    b_star_ms, request_ms = (1000 * latency.request_time(reference / f"fixed_length_{name}.json", application)
                             for name in ("b_star", "b_star_star"))
    assert (b_star_ms, request_ms) == pytest.approx((10127, 9533), abs=5)
    units = {u["unit_id"]: u for u in base_units()}
    rows = allocate.ranking(allocate.read_gains(reference / "unit_gains.csv", "fp8_block"), units, costs, request_ms)
    recipe = yaml.safe_load((REPOSITORY / "configs" / "recipe.yaml").read_text())["units"]
    assert {r["unit"] for r in rows if r["cost_pct"] <= 20} == {u for u, s in recipe.items() if s == "fp8_block"}
    assert [sum(r["cost_pct"] <= budget for r in rows) for budget in (2, 5, 10, 20)] == [27, 50, 80, 129]
