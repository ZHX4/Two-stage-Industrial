"""Per-user chronological split (primary protocol, Q07).

Two variants:

* ``tie_safe=True`` (default, Phase 3.1): interactions with the same (user, timestamp) are never
  divided across partitions. Boundaries are chosen BETWEEN distinct-timestamp groups of each user
  so that the cumulative train / train+valid counts are as close as possible to 80% / 90%.
* ``tie_safe=False`` (legacy, Phase 3 / run1): cut by row rank after a stable sort. Ties on the
  timestamp can straddle a boundary and are then ordered by file order, which is NOT verified
  chronology. Kept only to reproduce and quantify the earlier results.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.data.schema import ITEM, TIME, USER
from recsys.splits.temporal import SplitResult

TRAIN, VALID, TEST = 0, 1, 2


def _choose_group_boundaries(sizes: np.ndarray, train_frac: float, valid_end_frac: float) -> tuple[int, int] | None:
    """Pick group indices ``(c1, c2)`` so groups ``[0,c1)`` -> train, ``[c1,c2)`` -> valid, ``[c2,m)`` -> test.

    Minimises ``|cum[c1] - train_frac*n| + |cum[c2] - valid_end_frac*n|`` (cum = cumulative row counts
    at the boundary) subject to all three parts being non-empty; exact search in O(m) via suffix
    minima. Ties are broken toward the smaller boundary index. Returns ``None`` if fewer than three
    distinct timestamp groups exist.
    """
    m = len(sizes)
    if m < 3:
        return None
    n = sizes.sum()
    cum = np.cumsum(sizes)  # cum[j-1] = rows in the first j groups
    c = np.arange(1, m)  # candidate boundaries 1..m-1, cumulative count = cum[c-1]
    cost1 = np.abs(cum[c - 1] - train_frac * n)
    cost2 = np.abs(cum[c - 1] - valid_end_frac * n)
    # suffix argmin of cost2 over boundaries >= b
    rev_min = np.minimum.accumulate(cost2[::-1])[::-1]
    rev_arg = np.empty_like(c)
    best = len(c) - 1
    for i in range(len(c) - 1, -1, -1):  # strict '<=' keeps the smaller index on ties
        if cost2[i] <= cost2[best]:
            best = i
        rev_arg[i] = best
    best_total, best_pair = np.inf, None
    for i in range(0, len(c) - 1):  # c1 index i (boundary i+1), c2 must be > c1 -> index >= i+1
        total = cost1[i] + rev_min[i + 1]
        if total < best_total - 1e-12:
            best_total, best_pair = total, (int(c[i]), int(c[rev_arg[i + 1]]))
    return best_pair


def _tie_safe_labels(df: pd.DataFrame, train_frac: float, valid_frac: float, min_interactions: int) -> tuple[np.ndarray, dict]:
    """Partition label (0/1/2) per row of ``df`` (sorted by user, time) plus diagnostics."""
    u = df[USER].to_numpy()
    t = df[TIME].to_numpy()
    new_user = np.r_[True, u[1:] != u[:-1]]
    new_group = new_user | np.r_[True, t[1:] != t[:-1]]
    gstart = np.flatnonzero(new_group)
    gsize = np.diff(np.r_[gstart, len(df)])
    ustart_g = np.flatnonzero(new_user[gstart])  # first group index of each user
    uend_g = np.r_[ustart_g[1:], len(gstart)]
    labels = np.zeros(len(df), dtype=np.int8)
    train_only_few_groups = train_only_short = 0
    devs = []  # per-user |actual train frac - target| and valid/test deviations
    for a, b in zip(ustart_g, uend_g):
        sizes = gsize[a:b]
        n = int(sizes.sum())
        if n < min_interactions:
            train_only_short += 1
            continue
        pair = _choose_group_boundaries(sizes, train_frac, train_frac + valid_frac)
        if pair is None:
            train_only_few_groups += 1
            continue
        c1, c2 = pair
        row0 = gstart[a]
        cum = np.r_[0, np.cumsum(sizes)]
        labels[row0 + cum[c1]: row0 + cum[c2]] = VALID
        labels[row0 + cum[c2]: row0 + n] = TEST
        devs.append((cum[c1] / n - train_frac, (cum[c2] - cum[c1]) / n - valid_frac, (n - cum[c2]) / n - (1 - train_frac - valid_frac)))
    d = np.abs(np.array(devs)) if devs else np.zeros((0, 3))
    diag = {
        "users_train_only_too_few_interactions": train_only_short,
        "users_train_only_fewer_than_3_distinct_timestamps": train_only_few_groups,
        "users_split": len(devs),
        "per_user_abs_fraction_deviation_mean": {"train": float(d[:, 0].mean()), "valid": float(d[:, 1].mean()), "test": float(d[:, 2].mean())} if len(d) else None,
        "per_user_abs_fraction_deviation_max": {"train": float(d[:, 0].max()), "valid": float(d[:, 1].max()), "test": float(d[:, 2].max())} if len(d) else None,
        "users_with_any_part_deviating_over_5pp": int((d.max(axis=1) > 0.05).sum()) if len(d) else 0,
    }
    return labels, diag


def per_user_chronological_split(
    interactions: pd.DataFrame,
    valid_frac: float = 0.1,
    test_frac: float = 0.1,
    min_interactions: int = 5,
    tie_safe: bool = True,
) -> SplitResult:
    """Earliest interactions of each user -> train, next -> valid, latest -> test.

    Args:
        interactions: canonical interaction frame.
        valid_frac, test_frac: target fractions of each user's interactions (train gets the rest).
        min_interactions: users with fewer interactions stay entirely in train.
        tie_safe: keep every (user, timestamp) group inside one partition (see module docstring).

    With ``tie_safe`` a user needs >= 3 distinct timestamps to contribute to valid AND test; others
    stay entirely in train (counted in ``meta``). Realised proportions deviate from the target when a
    user has large same-timestamp bursts; aggregate and per-user deviations are recorded in ``meta``.
    """
    df = interactions.sort_values([USER, TIME], kind="stable")
    if not tie_safe:
        rank = df.groupby(USER).cumcount()
        size = df.groupby(USER)[ITEM].transform("size")
        n_test = (size * test_frac).round().clip(lower=1).astype(int)
        n_valid = (size * valid_frac).round().clip(lower=1).astype(int)
        eligible = size >= min_interactions
        is_test = eligible & (rank >= size - n_test)
        is_valid = eligible & ~is_test & (rank >= size - n_test - n_valid)
        train = df[~is_test & ~is_valid]
        meta = {
            "protocol": "per_user_chronological", "tie_safe": False, "valid_frac": valid_frac, "test_frac": test_frac,
            "min_interactions": min_interactions,
            "sizes": {"train": len(train), "valid": int(is_valid.sum()), "test": int(is_test.sum())},
        }
        return SplitResult(train, df[is_valid], df[is_test], meta)

    labels, diag = _tie_safe_labels(df, 1.0 - valid_frac - test_frac, valid_frac, min_interactions)
    train, valid, test = df[labels == TRAIN], df[labels == VALID], df[labels == TEST]
    n = len(df)
    meta = {
        "protocol": "per_user_chronological", "tie_safe": True, "valid_frac": valid_frac, "test_frac": test_frac,
        "min_interactions": min_interactions,
        "target_ratios": [1.0 - valid_frac - test_frac, valid_frac, test_frac],
        "sizes": {"train": len(train), "valid": len(valid), "test": len(test)},
        "actual_ratios": [len(train) / n, len(valid) / n, len(test) / n],
        **diag,
    }
    return SplitResult(train, valid, test, meta)
