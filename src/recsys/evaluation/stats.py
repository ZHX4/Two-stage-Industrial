"""Uncertainty helpers: percentile bootstrap over users (fixed seed, chunked to bound memory)."""

from __future__ import annotations

import numpy as np

METHOD = ("percentile bootstrap over users: users are resampled with replacement, the metric is the macro mean "
          "of per-user values; the paired version resamples the same users for both models and bootstraps the mean "
          "of the per-user differences")


def _boot_means(values: np.ndarray, n_boot: int, seed: int, chunk: int = 250) -> np.ndarray:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    out = np.empty(n_boot)
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        out[s:s + m] = v[rng.integers(0, len(v), size=(m, len(v)))].mean(axis=1)
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile bootstrap CI of the mean of per-user values."""
    means = _boot_means(values, n_boot, seed)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0,
                          alpha: float = 0.05) -> dict:
    """Mean paired difference ``a - b`` over the same users with a percentile bootstrap CI.

    Returns the difference, the CI, whether the CI excludes 0, and the exact settings used.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        raise ValueError("paired bootstrap needs per-user vectors over the same users")
    d = a - b
    lo, hi = bootstrap_ci(d, n_boot, seed, alpha)
    return {"mean_diff": float(d.mean()), "ci_low": lo, "ci_high": hi, "ci_excludes_zero": bool(lo > 0 or hi < 0),
            "n_users": int(len(d)), "n_boot": int(n_boot), "seed": int(seed), "confidence": 1 - alpha, "method": METHOD}
