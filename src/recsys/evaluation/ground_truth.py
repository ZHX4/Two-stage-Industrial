"""Relevance labels and warm-start evaluation views (task-specific, explicit)."""

from __future__ import annotations

import pandas as pd

from recsys.data.schema import ITEM, USER, VALUE

DEFAULT_POSITIVE_THRESHOLD = 4.0  # team's provisional operational rule, NOT an instructor requirement


def relevant_items(eval_df: pd.DataFrame, threshold: float = DEFAULT_POSITIVE_THRESHOLD) -> dict[object, set]:
    """Map user -> held-out items with ``value >= threshold``. Original ratings are untouched.

    Unobserved pairs and lower ratings are NOT labelled as negatives; they are simply absent.
    """
    pos = eval_df[eval_df[VALUE] >= threshold]
    return {u: set(g) for u, g in pos.groupby(USER)[ITEM]}


def seen_items(history: pd.DataFrame) -> dict[object, set]:
    """Map user -> all items in the allowed history (any rating); excluded from recommendations."""
    return {u: set(g) for u, g in history.groupby(USER)[ITEM]}


def warm_relevant_items(
    train: pd.DataFrame, eval_df: pd.DataFrame, threshold: float = DEFAULT_POSITIVE_THRESHOLD
) -> tuple[dict[object, set], dict]:
    """Ground truth restricted to warm-start users and warm items, plus an exclusion report.

    A relevant item that never occurs in train cannot be retrieved by a train-fitted
    model, so the headline protocol drops it; the dropped counts are reported so the
    ceiling it imposes is visible.
    """
    full = relevant_items(eval_df, threshold)
    tu, ti = set(train[USER]), set(train[ITEM])
    warm: dict[object, set] = {}
    dropped_items = cold_user_pairs = 0
    for u, g in full.items():
        if u not in tu:
            cold_user_pairs += len(g)
            continue
        keep = {i for i in g if i in ti}
        dropped_items += len(g) - len(keep)
        if keep:
            warm[u] = keep
    return warm, {
        "users_with_relevant": len(full), "users_evaluated": len(warm),
        "relevant_pairs_total": sum(len(g) for g in full.values()),
        "relevant_pairs_dropped_cold_user": cold_user_pairs, "relevant_pairs_dropped_cold_item": dropped_items,
    }
