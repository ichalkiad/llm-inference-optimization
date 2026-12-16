"""
Where does a decoding step's time go? Reads Nsight Systems reports of a server under load.

  python -m llmopt.serving.launch --model <checkpoint> --nsys                      records a report per capture
  python stages/12_load/load_test.py --name profile --concurrency 32 --profile-after 60
  python stages/13_profiling/step_inventory.py workspace/results/server/<report>.nsys-rep

Every GPU kernel belongs to the engine step whose NVTX range last started before the kernel was launched. For the decode
steps the script reports, per step: the time between steps, the kernels' time, and the time of each category (weight
GEMMs by format, attention, recurrent state, ...), then the largest kernels with their launch size. "waves" is thread
blocks / SMs: a large kernel well below 1 leaves part of the GPU idle, which is often a launch rule and not the kernel.

Profile at the concurrency you serve, not only at one request: the bottleneck moves from reading the weights to the
per-request state. Needs nsys to convert a report (or pass its .sqlite export). Writes <report>.steps.csv.
"""

import argparse
import bisect
import collections
import csv
import re
import sqlite3
import statistics
import subprocess
from pathlib import Path

SKIP = 8                             # decode steps left out at the start of a capture
STEP = re.compile(r"^execute_(?:\d+_)?context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")

# The first pattern found in a kernel's demangled name wins. They fit vLLM 0.29 with FlashInfer 0.6.18 on Blackwell: if
# "other" is large, look at the kernel list and add patterns for your versions.
CATEGORIES = (
    ("GEMM NVFP4", r"cutlass::gemm::kernel::GemmUniversal"),
    ("GEMM FP8", r"cutlass_3x_gemm_fp8_blockwise"),
    ("GEMM BF16", r"cutlass::Kernel2<cutlass_80|gemvx|splitKreduce|nvjet|cublasLt::"),
    ("attention", r"^kernel_mha|reshape_and_cache|_fused_qk_rmsnorm_rope_gate"),
    ("recurrent state (GDN)", r"fused_sigmoid_gating_delta_rule|_causal_conv1d|gdn_decode_post_conv_mtp"),
    ("norm", r"^triton_red_fused.*rms_norm"),
    ("activation quantization", r"per_token_group_quant_8bit_kernel|cvt_fp16_to_fp4|silu_and_mul_per_block_quant"),
    ("copies", r"direct_copy_kernel_cuda|CatArrayBatchedCopy"),
    ("other", r""),
)


def category(name):
    return next(label for label, pattern in CATEGORIES if re.search(pattern, name))


def process(global_id):
    """nsys keeps the process in the upper bits of globalPid and globalTid, the thread in the lowest 24."""
    return global_id >> 24


def open_report(file):
    file = Path(file)
    if file.suffix != ".sqlite":
        export = file.with_suffix(".sqlite")
        if not export.exists():
            subprocess.run(["nsys", "export", "--type", "sqlite", "-o", str(export), str(file)], check=True)
        file = export
    return sqlite3.connect(f"file:{file}?mode=ro", uri=True)


def load_steps(db):
    """{process: [(start, phase, requests)]} from vLLM's NVTX ranges "execute_context_<n>(<tokens>)_generation_..."."""
    out = collections.defaultdict(list)
    query = ("SELECT n.start, n.globalTid, COALESCE(n.text, s.value) AS label FROM NVTX_EVENTS n "
             "LEFT JOIN StringIds s ON s.id = n.textId WHERE n.end IS NOT NULL AND label LIKE 'execute%' ORDER BY n.start")
    for start, thread, label in db.execute(query):
        match = STEP.match(label)
        if match:
            prefill, _, decode, tokens = map(int, match.groups())
            phase = "decode" if decode and not prefill else "mixed" if decode else "prefill"
            out[process(thread)].append((start, phase, decode, tokens))
    return out


def load_kernels(db):
    """{process: [(launch time, start, end, short name, demangled name, thread blocks)]}"""
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    launches = {(process(thread), correlation): start for correlation, thread, start in
                db.execute("SELECT correlationId, globalTid, start FROM CUPTI_ACTIVITY_KIND_RUNTIME")}
    out = collections.defaultdict(list)
    for start, end, correlation, pid, short, full, x, y, z in db.execute(
            "SELECT start, end, correlationId, globalPid, shortName, demangledName, gridX, gridY, gridZ "
            "FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end IS NOT NULL"):
        launched = launches.get((process(pid), correlation))
        if launched is not None:
            out[process(pid)].append((launched, start, end, names.get(short, "?"), names.get(full, "?"), x * y * z))
    return out


def decode_steps(db):
    """[(requests, tokens, ms to the next step, [kernels])] for the decode steps of a report."""
    steps, kernels, out = load_steps(db), load_kernels(db), []
    for pid, ranges in steps.items():
        starts, members = [r[0] for r in ranges], collections.defaultdict(list)
        for kernel in kernels.get(pid, []):
            members[bisect.bisect_right(starts, kernel[0]) - 1].append(kernel)
        chosen = [i for i, r in enumerate(ranges[:-1]) if r[1] == "decode" and members[i]][SKIP:]
        out += [(ranges[i][2], ranges[i][3], (starts[i + 1] - starts[i]) / 1e6, members[i]) for i in chosen]
    return out


def busy_ms(kernels):
    """Time with at least one kernel running."""
    total, reached = 0, 0
    for start, end in sorted((k[1], k[2]) for k in kernels):
        total += max(0, end - max(start, reached))
        reached = max(reached, end)
    return total / 1e6


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", nargs="+")
    parser.add_argument("--sms", type=int, default=188, help="the GPU's SM count (RTX PRO 6000 Blackwell: 188)")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()
    for report in args.reports:
        db = open_report(report)
        steps = decode_steps(db)
        db.close()
        if not steps:
            print(f"{report}: no decode steps with kernels. Was the server started with --nsys?")
            continue
        by_category, by_kernel = collections.Counter(), collections.defaultdict(lambda: [0.0, 0])
        for _, _, _, kernels in steps:
            for _, start, end, short, full, blocks in kernels:
                by_category[category(full)] += (end - start) / 1e6
                entry = by_kernel[(category(full), short, blocks)]
                entry[0] += (end - start) / 1e6
                entry[1] += 1
        total = sum(by_category.values())
        print(f"{report}\n   {len(steps)} decode steps, median {statistics.median(s[0] for s in steps):.0f} requests and "
              f"{statistics.median(s[1] for s in steps):.0f} tokens; {statistics.median(s[2] for s in steps):.2f} ms "
              f"between steps, {statistics.median(busy_ms(s[3]) for s in steps):.2f} ms with a kernel running, "
              f"{statistics.median(len(s[3]) for s in steps):.0f} kernels")
        for name, ms in by_category.most_common():
            print(f"   {name:26s} {ms / len(steps):8.3f} ms per step {100 * ms / total:6.1f}%")
        rows = [{"category": c, "kernel": k, "thread_blocks": b, "waves": round(b / args.sms, 2),
                 "launches_per_step": round(n / len(steps), 2), "ms_per_step": round(ms / len(steps), 4),
                 "us_per_launch": round(1000 * ms / n, 2)}
                for (c, k, b), (ms, n) in sorted(by_kernel.items(), key=lambda item: -item[1][0])]
        print(f"   {'largest kernels':40s} {'blocks':>8s} {'waves':>7s} {'launches':>9s} {'ms/step':>8s}")
        for row in rows[:args.top]:
            print(f"   {row['kernel'][:40]:40s} {row['thread_blocks']:8d} {row['waves']:7.2f} "
                  f"{row['launches_per_step']:9.1f} {row['ms_per_step']:8.3f}")
        file = Path(report).with_suffix(".steps.csv")
        with open(file, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"   {file}")


if __name__ == "__main__":
    main()
