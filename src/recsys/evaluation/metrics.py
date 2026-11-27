"""Recall@K, nDCG@K and candidate recall with explicit, documented conventions.

Conventions (docs/06_EXPERIMENT_PROTOCOL.md):
* Binary relevance. ``Recall@K(u) = |top-K ∩ G_u| / |G_u|`` (denominator is ALL relevant
  test items, not ``min(K, |G_u|)``).
* ``nDCG@K`` uses gain 1 and discount ``1/log2(rank+1)``; IDCG assumes ``min(|G_u|, K)`` hits first.
* Candidate recall is Recall over the full candidate list with the same ``G_u``.
* Users with ``|G_u| = 0`` are excluded from macro averages and counted in the output.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence


def recall_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Fraction of ``relevant`` found in the first ``k`` ranked items."""
    if not relevant:
        raise ValueError("recall undefined for empty relevant set")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def ndcg_at_k(ranked: Sequence, relevant: set, k: int) -> float:
    """Binary nDCG@k."""
    if not relevant:
        raise ValueError("nDCG undefined for empty relevant set")
    dcg = sum(1.0 / math.log2(r + 2) for r, item in enumerate(ranked[:k]) if item in relevant)
    idcg = sum(1.0 / math.log2(r + 2) for r in range(min(len(relevant), k)))
    return dcg / idcg


def candidate_recall(candidates: Sequence, relevant: set) -> float:
    """Recall of a full candidate list against the same relevant set used end-to-end."""
    return recall_at_k(candidates, relevant, len(candidates)) if len(candidates) else 0.0


def macro_evaluate(
    rankings: Mapping[object, Sequence], truth: Mapping[object, set], k: int
) -> dict:
    """Macro-average Recall@k and nDCG@k over users with at least one relevant item.

    Args:
        rankings: user -> ranked item list.
        truth: user -> relevant held-out items. Users missing from ``rankings`` count as empty lists.
    Returns:
        dict with ``recall``, ``ndcg``, ``n_users`` (evaluated) and ``n_excluded_no_relevant``.
    """
    rec, ndcg, excluded = [], [], 0
    for u, g in truth.items():
        if not g:
            excluded += 1
            continue
        lst = list(rankings.get(u, []))
        rec.append(recall_at_k(lst, g, k))
        ndcg.append(ndcg_at_k(lst, g, k))
    n = len(rec)
    return {
        "k": k, "n_users": n, "n_excluded_no_relevant": excluded,
        "recall": sum(rec) / n if n else float("nan"), "ndcg": sum(ndcg) / n if n else float("nan"),
    }


def macro_candidate_recall(candidates: Mapping[object, Sequence], truth: Mapping[object, set]) -> dict:
    """Macro candidate recall plus micro counts (hits / total relevant)."""
    vals, hits, total, excluded = [], 0, 0, 0
    for u, g in truth.items():
        if not g:
            excluded += 1
            continue
        c = candidates.get(u, [])
        vals.append(candidate_recall(c, g))
        hits += len(set(c) & g)
        total += len(g)
    return {
        "n_users": len(vals), "n_excluded_no_relevant": excluded,
        "macro_recall": sum(vals) / len(vals) if vals else float("nan"),
        "micro_recall": hits / total if total else float("nan"), "hits": hits, "relevant_total": total,
    }
