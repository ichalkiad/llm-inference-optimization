"""
Paired statistics: two models answer the same items, so their difference is judged item by item.

One run a side gives the counts b (baseline right, candidate wrong) and c (the reverse). Several runs a side give each
item a score between 0 and 1 (the share of runs that got it right), which removes part of the run-to-run noise.
"""

import math
import statistics

Z90 = 1.6448536269514722
Z95 = 1.959963984540054


def mcnemar_exact_p(b, c):
    """Two-sided exact McNemar test: binomial test of b out of b + c at 0.5."""
    from scipy.stats import binomtest
    return 1.0 if b + c == 0 else float(binomtest(b, b + c, 0.5).pvalue)


def holm(p_values):
    """Holm-adjusted p-values, in the order of the input."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def paired_difference(candidate, baseline, z=Z90):
    """
    candidate, baseline: per-item scores in the same order (0/1 for one run, a mean for several). Returns the mean
    difference, its standard error and interval in percentage points. With one run a side this is the Wald interval of
    the paired table: se = sqrt(b + c - (b - c)^2 / N) / N.
    """
    if len(candidate) != len(baseline) or not candidate:
        raise ValueError("both sides need the same, non-empty list of items")
    x = [a - b for a, b in zip(candidate, baseline)]
    n, mean = len(x), statistics.fmean(x)
    se = math.sqrt(sum((v - mean) ** 2 for v in x) / n / n)
    return {"n": n, "delta_pp": 100 * mean, "se_pp": 100 * se,
            "low_pp": 100 * (mean - z * se), "high_pp": 100 * (mean + z * se)}


def bootstrap_interval(function, rows, level=0.95, draws=2000, seed=0):
    """Percentile interval of function(resampled rows)."""
    import random
    rng = random.Random(seed)
    values = sorted(function([rows[rng.randrange(len(rows))] for _ in rows]) for _ in range(draws))
    tail = (1 - level) / 2
    return values[int(tail * draws)], values[min(draws - 1, int((1 - tail) * draws))]


def percentile(values, q):
    """Linear-interpolation percentile, q in [0, 100]."""
    ordered = sorted(values)
    if not ordered:
        return math.nan
    k = (len(ordered) - 1) * q / 100
    low = math.floor(k)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (k - low)
