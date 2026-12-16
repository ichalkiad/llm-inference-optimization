"""
The three figures a decision needs. PNG files; the notes belong in your caption, so the images have none.

  python -m llmopt.plots gate --scores reference/benchmark_runs.csv --baseline BF16_run{1..4} \\
      --model "B*=B_star_run1,B_star_run2,B_star_run3,B_star_run4" --model "RC1=RC1_run1,RC1_run2,RC1_run3,RC1_run4"
  python -m llmopt.plots tails b_star recipe --reference bf16          runs of stages/03_kl_proxy: engine_gap.py,
                                                                       or score_recipe.py --save-positions
  python -m llmopt.plots load workspace/results/load/comparison.csv    tables of stages/12_load/analyse.py
  python -m llmopt.plots load reference/load_tests.csv --by mtp_k --where kv_cache=bf16 gdn_state=fp32 max_num_seqs=256

gate    each model's accuracy difference from the baseline with its 90% interval: pooled, and per task
tails   per stratum, the share of response positions whose KL exceeds x, x in multiples of the noise floor
load    output tokens per second and time per token against concurrency; hollow markers: requests were preempted
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from llmopt import config
from llmopt.eval.results import item_scores, runs_from_csv, runs_from_folders
from llmopt.stats import paired_difference

# Categorical colours in an order whose neighbours stay apart with colour-blind vision; the first three do in any order.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
REFERENCE, INK, INK_LIGHT, GRID = "#898781", "#191919", "#666666", "#e4e4e2"


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": 160, "savefig.bbox": "tight", "font.size": 9, "axes.titlesize": 9,
        "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK_LIGHT,
        "axes.labelcolor": INK, "xtick.color": INK_LIGHT, "ytick.color": INK_LIGHT, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "lines.linewidth": 2,
        "legend.frameon": False})
    return plt


def colors(count, limit=len(COLORS)):
    if count > limit:
        raise SystemExit(f"{count} series in one figure: draw at most {limit}")
    return COLORS[:count]


def gate(args):
    rules = config.load_config("gate.yaml")
    models = {}
    for text in args.model:
        label, _, runs = text.partition("=")
        models[label] = (runs or label).split(",")
    names = list(dict.fromkeys([r for runs in models.values() for r in runs] + args.baseline))
    table = runs_from_csv(args.scores, names) if args.scores else runs_from_folders(names)
    tasks = list(rules["tasks"])
    plt = pyplot()
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 1.6 + 0.5 * len(models) * max(1, len(tasks) / 2)),
                                      width_ratios=(1, 1.2))
    for place, ((label, runs), color) in enumerate(zip(models.items(), colors(len(models)))):
        pooled = ([], [])
        for number, task in enumerate(tasks):
            scores = item_scores(table[task], runs, args.baseline)
            for side, values in zip(pooled, scores):
                side.extend(values)
            y = -number - 0.7 * (place + 0.5) / len(models) + 0.35
            interval(right, y, paired_difference(*scores), color)
        result = paired_difference(*pooled)
        interval(left, -place, result, color)
        left.annotate(f"{result['delta_pp']:+.2f}", (result["high_pp"], -place), (6, 0), textcoords="offset points",
                      va="center", fontsize=8)
    margin, floors = rules["pooled_margin_pp"], {rule["floor_pp"] for rule in rules["tasks"].values()}
    left.axvspan(-margin, margin, color=GRID, alpha=0.6, lw=0)
    left.set_yticks([-i for i in range(len(models))], list(models))
    left.set_ylim(-len(models) + 0.4, 0.6)
    left.set_title(f"All tasks pooled: inside ±{margin:g} pp")
    for floor in floors:
        right.axvline(-floor, color=INK, lw=1, ls="--")
    right.set_yticks([-i for i in range(len(tasks))], tasks)
    right.set_title(f"Each task: above {', '.join(f'−{f:g}' for f in sorted(floors))} pp")
    for axis in (left, right):
        axis.axvline(0, color=INK_LIGHT, lw=1)
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("accuracy difference from the baseline (pp), 90% interval")
    if len(models) > 1:
        fig.legend(handles=[plt.Line2D([], [], color=c, marker="o", label=m) for m, c in zip(models, COLORS)],
                   loc="upper center", ncols=len(models), bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return fig


def interval(axis, y, result, color):
    axis.plot([result["low_pp"], result["high_pp"]], [y, y], color=color, solid_capstyle="round")
    axis.plot(result["delta_pp"], y, "o", color=color, ms=8, mec="white", mew=1.5)


def positions(file, stratum_of):
    """{stratum: sorted KL of its positions} from a <name>_positions.safetensors file."""
    import numpy as np
    from safetensors.numpy import load_file
    out = {}
    for key, values in load_file(str(file)).items():
        record, _, kind = key.rpartition(".")
        if kind == "kl":
            out.setdefault(stratum_of(record), []).append(values)
    return {s: np.sort(np.concatenate(v).astype(float)) for s, v in out.items()}


def draw_tails(series, reference, floors, titles):
    """series: {label: {stratum: sorted KL}}; reference: the same for one label, in grey; titles: {stratum: title}."""
    import numpy as np
    from matplotlib.ticker import FuncFormatter
    plt = pyplot()
    strata = [s for s in titles if any(s in values for values in series.values())]
    rows = -(-len(strata) // 3)
    fig, axes = plt.subplots(rows, 3, figsize=(9.6, 0.6 + 2.35 * rows), sharex=True, sharey=True, squeeze=False)
    grid = np.logspace(-2, 5, 281)
    lines = [(label, values, REFERENCE) for label, values in reference.items()]
    lines += [(label, values, c) for (label, values), c in zip(series.items(), colors(len(series), 3))]
    for axis, stratum in zip(axes.flat, strata):
        for _, values, color in lines:
            if stratum in values:
                kl = values[stratum]
                above = 100 * (1 - np.searchsorted(kl / floors[stratum], grid, side="right") / len(kl))
                axis.step(grid, np.where(above > 0, above, np.nan), where="post", color=color, lw=1.6)
        axis.axvline(1, color=INK_LIGHT, lw=1, ls=":")
        axis.set(xscale="log", yscale="log", ylim=(1e-3, 130), title=titles[stratum])
        axis.set_xticks([1e-2, 1, 1e2, 1e4], ["0.01", "1", "100", "10,000"])
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.tick_params(labelsize=8)
    for axis in axes.flat[len(strata):]:
        axis.set_visible(False)
    axes[0][0].annotate("noise floor", (1, 2e-3), (3, 0), textcoords="offset points", fontsize=7, color=INK_LIGHT)
    fig.supxlabel("KL at a response position, in noise floors", fontsize=9)
    fig.supylabel("% of positions above", fontsize=9)
    fig.legend(handles=[plt.Line2D([], [], color=c, label=label) for label, _, c in lines], loc="upper center",
               ncols=len(lines), bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    return fig


def tails(args):
    folders = [config.path("results") / f for f in ("kl_engine", "kl")]
    floors = json.loads((config.path("results") / "kl" / "noise_floor.json").read_text(encoding="utf-8"))
    floors = {s: v["mean"] for s, v in floors.items()}

    def read(name):                                   # record ids are <stratum>-<split>-<number>
        files = [folder / f"{name}_positions.safetensors" for folder in folders]
        file = next((f for f in files if f.is_file()), None)
        if file is None:
            raise SystemExit(f"none of these exists: {', '.join(map(str, files))}")
        return positions(file, lambda record: record.rsplit("-", 2)[0])
    series = {name: read(name) for name in args.names}
    reference = {args.reference: read(args.reference)} if args.reference else {}
    return draw_tails(series, reference, floors, {s: s.replace("_", " ") for s in config.stratum_weights()})


def load(args):
    rows = []
    for file in args.tables:
        with open(file, encoding="utf-8", newline="") as handle:
            rows += [r for r in csv.DictReader(handle) if r.get("concurrency") and r.get("output_tokens_per_s")]
    for condition in args.where:
        key, _, value = condition.partition("=")
        rows = [r for r in rows if r.get(key) == value]
    series = {}
    for row in rows:
        label = ", ".join(f"{key} {row[key]}" if key != "name" else row[key] for key in args.by)
        series.setdefault(label, {}).setdefault(int(float(row["concurrency"])), []).append(row)
    if not series:
        raise SystemExit("no load points left to draw")
    plt = pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    shown = (("output_tokens_per_s", "Output tokens per second"), ("tpot_p50_ms", "Time per output token, median (ms)"))
    for axis, (metric, title) in zip(axes, shown):
        for (label, points), color in zip(series.items(), colors(len(series))):
            x = sorted(points)
            y = [statistics.fmean(float(r[metric]) for r in points[c]) for c in x]      # the mean of repeated points
            axis.plot(x, y, color=color, label=label)
            for c, value in zip(x, y):
                full = any(float(r.get("preemptions") or 0) > 0 for r in points[c])
                axis.plot(c, value, "o", ms=8, mec=color, mew=1.5, mfc="white" if full else color)
        axis.set(title=title, xlabel="requests in flight", ylim=(0, None), xlim=(0, None))
    if len(series) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncols=min(4, len(series)),
                   bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("gate")
    p.add_argument("--model", action="append", required=True, metavar="LABEL=RUN,RUN")
    p.add_argument("--baseline", nargs="+", required=True)
    p.add_argument("--scores", help="a CSV with the runs as columns (default: <results>/eval/<run>/)")
    p = commands.add_parser("tails")
    p.add_argument("names", nargs="+", help="at most three")
    p.add_argument("--reference", help="drawn in grey, e.g. the BF16 model through vLLM")
    p = commands.add_parser("load")
    p.add_argument("tables", nargs="+")
    p.add_argument("--by", nargs="+", default=["name"], help="the columns that name a line")
    p.add_argument("--where", nargs="*", default=[], metavar="COLUMN=VALUE")
    for p in commands.choices.values():
        p.add_argument("--out", help="default: <results>/figures/<command>.png")
    args = parser.parse_args()
    out = Path(args.out or config.path("results") / "figures" / f"{args.command}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    {"gate": gate, "tails": tails, "load": load}[args.command](args).savefig(out)
    print(out)


if __name__ == "__main__":
    main()
