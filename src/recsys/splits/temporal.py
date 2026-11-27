"""Global chronological split (primary protocol)."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from recsys.data.schema import TIME


@dataclass
class SplitResult:
    """Train/validation/test frames plus a description of how they were cut."""

    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame
    meta: dict = field(default_factory=dict)


def global_temporal_split(
    interactions: pd.DataFrame, ratios: tuple[float, float, float] = (0.8, 0.1, 0.1)
) -> SplitResult:
    """Split by absolute time: train < valid < test, for all users at once.

    Cut timestamps are the timestamps of the rows at the 80% / 90% quantile of the
    time-sorted interactions. ``train = t < c1``, ``valid = c1 <= t < c2``,
    ``test = t >= c2``; rows tied on a cut timestamp therefore all go to the *later*
    partition, so no timestamp is shared between partitions and the actual
    fractions may deviate slightly from the requested ones (recorded in ``meta``).

    Raises:
        ValueError: ratios invalid or the data cannot be cut into three non-empty parts.
    """
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-9 or min(ratios) <= 0:
        raise ValueError(f"ratios must be 3 positive numbers summing to 1, got {ratios}")
    ts = interactions[TIME].to_numpy()
    s = pd.Series(ts).sort_values().to_numpy()
    n = len(s)
    c1 = int(s[int(n * ratios[0])])
    c2 = int(s[min(int(n * (ratios[0] + ratios[1])), n - 1)])
    if not c1 < c2:
        raise ValueError(f"degenerate cut timestamps c1={c1}, c2={c2}; cannot form three partitions")
    train = interactions[interactions[TIME] < c1]
    valid = interactions[(interactions[TIME] >= c1) & (interactions[TIME] < c2)]
    test = interactions[interactions[TIME] >= c2]
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("a partition is empty")
    meta = {
        "protocol": "global_temporal", "requested_ratios": list(ratios),
        "cut_valid_start": c1, "cut_test_start": c2,
        "sizes": {"train": len(train), "valid": len(valid), "test": len(test)},
        "actual_ratios": [len(train) / n, len(valid) / n, len(test) / n],
    }
    return SplitResult(train, valid, test, meta)
