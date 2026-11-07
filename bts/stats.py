"""Statistics for paired comparisons: bootstrap confidence intervals and exact McNemar tests."""
from __future__ import annotations

from math import comb

import numpy as np


def bootstrap_ci(values, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile CI of the mean of `values`."""
    v = np.asarray(values, float)
    if v.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n_boot, v.size))].mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def bootstrap_metric_ci(fn, n: int, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """CI of an arbitrary metric fn(indices) over resampled example indices."""
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def paired_diff_ci(a, b, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Mean of (b - a) on paired examples, with a paired bootstrap CI."""
    d = np.asarray(b, float) - np.asarray(a, float)
    lo, hi = bootstrap_ci(d, n_boot, seed, alpha)
    return float(d.mean()) if d.size else float("nan"), lo, hi


def mcnemar_exact(a_correct, b_correct):
    """Exact two-sided McNemar test on paired binary outcomes.

    Returns (n_a_only, n_b_only, p): examples only A gets right, only B gets right, p-value.
    """
    a = np.asarray(a_correct, bool)
    b = np.asarray(b_correct, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, float(min(1.0, p))


def f1_from(preds, labels, idx=None):
    p = np.asarray(preds)
    y = np.asarray(labels)
    if idx is not None:
        p, y = p[idx], y[idx]
    tp = np.sum((p == "yes") & (y == "yes"))
    fp = np.sum((p == "yes") & (y == "no"))
    fn = np.sum((p == "no") & (y == "yes"))
    return float(2 * tp / (2 * tp + fp + fn)) if tp else 0.0
