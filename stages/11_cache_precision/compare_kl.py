"""
Does a cache precision change the model's answers? KL of two engine settings, paired position by position.

  python stages/03_kl_proxy/engine_gap.py --name final --model <checkpoint> \\
      --engine-args '{"attention_backend": "FLASHINFER"}'
  python stages/03_kl_proxy/engine_gap.py --name state_bf16 --model <checkpoint> \\
      --engine-args '{"attention_backend": "FLASHINFER", "mamba_ssm_cache_dtype": "bfloat16"}'
  python stages/11_cache_precision/compare_kl.py final state_bf16

Both runs score the same tokens, so the difference is far more precise than either value. The intervals resample whole
records within each stratum. --bins also splits the positions by their place in the sequence: a cache that loses
precision over time shows a difference that grows with the position.
This is one prefill pass over a fixed text. It cannot see errors that build up while decoding, such as a recurrent state
rounded after every token: also run the benchmarks, several times (stages/01_evaluation).
"""

import argparse

import numpy as np

from llmopt import config

DRAWS = 5000


def load(name):
    """{record: KL per scored position}"""
    from safetensors.numpy import load_file
    file = config.path("results") / "kl_engine" / f"{name}_positions.safetensors"
    return {k[:-len(".kl")]: v.astype(np.float64) for k, v in load_file(str(file)).items() if k.endswith(".kl")}


def difference(a, b, records, rng):
    """(mean of a, mean of b - a, bootstrap draws of it) over the positions of these records."""
    sums = np.array([(b[r] - a[r]).sum() for r in records])
    counts = np.array([len(a[r]) for r in records])
    picks = rng.integers(0, len(records), (DRAWS, len(records)))
    return (sum(a[r].sum() for r in records) / counts.sum(), sums.sum() / counts.sum(),
            sums[picks].sum(1) / counts[picks].sum(1))


def line(label, base, delta, draws):
    low, high = np.quantile(draws, (0.025, 0.975))
    print(f"{label:22s} {base:10.3e} {100 * delta / base:+7.1f}% [{100 * low / base:+.1f}, {100 * high / base:+.1f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("baseline")
    parser.add_argument("candidate")
    parser.add_argument("--bins", type=int, nargs="*", default=[8192, 16384, 24576])
    args = parser.parse_args()
    a, b, rng = load(args.baseline), load(args.candidate), np.random.default_rng(0)
    strata = {}
    for record in sorted(set(a) & set(b)):
        strata.setdefault(record.rsplit("-", 2)[0], []).append(record)
    weights = {s: w for s, w in config.stratum_weights().items() if s in strata}
    norm, parts = sum(weights.values()), {s: difference(a, b, records, rng) for s, records in strata.items()}
    print(f"KL to BF16: {args.candidate} against {args.baseline} (95% interval)")
    line("weighted mean", *(sum(w * parts[s][i] for s, w in weights.items()) / norm for i in range(3)))
    for stratum in weights:
        line(f"  {stratum}", *parts[stratum])
    from llmopt.scoring import load_reference
    places = {r: load_reference(config.path("references"), r)["positions"].numpy() for rs in strata.values() for r in rs}
    edges = [0, *args.bins, 10**9]
    for low, high in zip(edges, edges[1:]):
        masks = {r: (p >= low) & (p < high) for r, p in places.items()}
        inside = [r for r, m in masks.items() if m.any()]
        if inside:
            line(f"  positions from {low:,}", *difference({r: a[r][masks[r]] for r in inside},
                                                          {r: b[r][masks[r]] for r in inside}, inside, rng))


if __name__ == "__main__":
    main()
