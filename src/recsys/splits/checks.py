"""Explicit leakage and invariant checks. Each raises AssertionError with a clear message."""

from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from recsys.data.schema import ITEM, TIME, USER
from recsys.preprocessing.mappings import IdMapper
from recsys.splits.temporal import SplitResult


def assert_no_pair_overlap(split: SplitResult) -> None:
    """No (user, item) pair may appear in more than one partition (train/test overlap)."""
    keys = {n: set(zip(p[USER], p[ITEM])) for n, p in
            (("train", split.train), ("valid", split.valid), ("test", split.test))}
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        both = keys[a] & keys[b]
        assert not both, f"{len(both)} (user,item) pairs shared between {a} and {b}"


def assert_global_time_order(split: SplitResult) -> None:
    """Global protocol: every train timestamp < every valid timestamp < every test timestamp."""
    assert split.train[TIME].max() < split.valid[TIME].min(), "future leakage: train overlaps valid in time"
    assert split.valid[TIME].max() < split.test[TIME].min(), "future leakage: valid overlaps test in time"


def assert_per_user_time_order(split: SplitResult) -> None:
    """Per-user protocol: for each user, train <= valid <= test in time (ties allowed)."""
    tr = split.train.groupby(USER)[TIME].max()
    va_min = split.valid.groupby(USER)[TIME].min()
    va_max = split.valid.groupby(USER)[TIME].max()
    te_min = split.test.groupby(USER)[TIME].min()
    j = pd.concat([tr.rename("tr"), va_min.rename("vmin"), va_max.rename("vmax"), te_min.rename("tmin")],
                  axis=1, join="inner")
    assert (j.tr <= j.vmin).all(), "per-user leakage: a train row is later than a valid row"
    assert (j.vmax <= j.tmin).all(), "per-user leakage: a valid row is later than a test row"


def assert_per_user_strict_time_order(split: SplitResult) -> None:
    """Tie-safe per-user protocol: for every user, max(train ts) < min(valid ts) <= max(valid ts) < min(test ts).

    Strict inequalities mean no (user, timestamp) group is shared between partitions, so no tied
    interactions are ordered by file position.
    """
    tr = split.train.groupby(USER)[TIME].max()
    va_min = split.valid.groupby(USER)[TIME].min()
    va_max = split.valid.groupby(USER)[TIME].max()
    te_min = split.test.groupby(USER)[TIME].min()
    j = pd.concat([tr.rename("tr"), va_min.rename("vmin"), va_max.rename("vmax"), te_min.rename("tmin")],
                  axis=1, join="inner")
    assert (j.tr < j.vmin).all(), "tie leakage: a user's train and valid rows share a timestamp (or are reversed)"
    assert (j.vmax < j.tmin).all(), "tie leakage: a user's valid and test rows share a timestamp (or are reversed)"


def count_tied_groups_split(split: SplitResult) -> int:
    """Number of (user, timestamp) groups present in more than one partition (0 for a tie-safe split)."""
    parts = []
    for name, p in (("train", split.train), ("valid", split.valid), ("test", split.test)):
        parts.append(p[[USER, TIME]].drop_duplicates().assign(_p=name))
    allg = pd.concat(parts)
    return int((allg.groupby([USER, TIME])["_p"].nunique() > 1).sum())


def count_tied_timestamps_global(split: SplitResult) -> int:
    """Number of timestamps present in more than one partition of a global split (must be 0)."""
    sets = [set(split.train[TIME]), set(split.valid[TIME]), set(split.test[TIME])]
    return len((sets[0] & sets[1]) | (sets[0] & sets[2]) | (sets[1] & sets[2]))


def assert_mapper_train_only(mapper: IdMapper, train: pd.DataFrame, column: str) -> None:
    """The id mapping must contain exactly the ids present in train (no valid/test ids)."""
    expected = set(train[column].unique().tolist())
    got = set(mapper.raw.tolist())
    assert got == expected, f"mapper for '{column}' not train-only: extra={len(got - expected)}, missing={len(expected - got)}"


def cold_start_report(train: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    """Count evaluation rows/users/items that are unseen in train (cold-start exposure)."""
    tu, ti = set(train[USER]), set(train[ITEM])
    cu = ~eval_df[USER].isin(tu)
    ci = ~eval_df[ITEM].isin(ti)
    return {
        "eval_rows": int(len(eval_df)),
        "rows_with_cold_user": int(cu.sum()), "rows_with_cold_item": int(ci.sum()),
        "rows_warm_both": int((~cu & ~ci).sum()),
        "cold_users": int(eval_df.loc[cu, USER].nunique()), "cold_items": int(eval_df.loc[ci, ITEM].nunique()),
    }


def validate_candidate_lists(
    candidates: Mapping[object, Sequence], seen: Mapping[object, set], min_budget: int, max_budget: int,
    catalogue: set | None = None,
) -> dict:
    """Check Stage-1 outputs: unique, unseen, in catalogue, count within the budget range.

    Lists shorter than ``min_budget`` are tolerated only when the user's eligible
    catalogue is smaller; the caller must pass ``catalogue`` for that check. Returns
    a report with the number of short lists (to be disclosed, never hidden).
    """
    short = 0
    for u, c in candidates.items():
        assert len(set(c)) == len(c), f"user {u}: duplicate candidates"
        assert len(c) <= max_budget, f"user {u}: {len(c)} candidates exceed budget {max_budget}"
        assert not (set(c) & seen.get(u, set())), f"user {u}: candidates contain already-seen items"
        if catalogue is not None:
            assert set(c) <= catalogue, f"user {u}: candidates outside catalogue"
        if len(c) < min_budget:
            short += 1
            if catalogue is not None:
                eligible = len(catalogue - seen.get(u, set()))
                assert len(c) == eligible, f"user {u}: short list ({len(c)}) but {eligible} eligible items"
    return {"users": len(candidates), "short_lists": short}
