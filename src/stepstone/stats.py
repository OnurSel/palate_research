"""Uncertainty and significance (proposal sections 8 and 9).

* 95% CI: percentile bootstrap over users (10,000 resamples) of a per-user metric.
* Paired difference: bootstrap CI of the mean per-user difference (effect size).
* Decision: paired Wilcoxon signed-rank p-values, Holm–Bonferroni across a family.
Users with NaN (e.g. outside the new-cuisine group) are dropped pairwise.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

N_BOOT = 10_000


def bootstrap_ci(x: np.ndarray, n_boot: int = N_BOOT, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """(mean, low, high) percentile CI of the mean over users."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    # resample in chunks to keep memory small for ~16k users
    means = np.empty(n_boot)
    chunk = 500
    for s in range(0, n_boot, chunk):
        idx = rng.integers(0, len(x), size=(min(chunk, n_boot - s), len(x)))
        means[s:s + len(idx)] = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(x.mean()), float(lo), float(hi)


def paired_diff_ci(a: np.ndarray, b: np.ndarray, **kw) -> tuple[float, float, float]:
    """CI of mean(a - b) over users present in both."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return bootstrap_ci(a[ok] - b[ok], **kw)


def wilcoxon_p(a: np.ndarray, b: np.ndarray) -> float:
    """Two-sided paired Wilcoxon signed-rank p-value (zero differences dropped)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    d = a[ok] - b[ok]
    if not np.any(d != 0):
        return 1.0
    return float(stats.wilcoxon(d, zero_method="wilcox").pvalue)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni adjusted p-values (monotone, capped at 1)."""
    names = sorted(pvals, key=pvals.get)
    m = len(names)
    out, running = {}, 0.0
    for i, n in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvals[n]))
        out[n] = running
    return out
