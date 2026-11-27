"""Ranking and rating evaluation of a fitted baseline under one (fit data, eval data) pair.

Two ground truths are reported side by side, never merged silently:
* ``headline``  - warm-start: relevant eval items whose user AND item occur in the fit data.
* ``all_relevant`` - every relevant eval item; users unknown to the model receive the popularity
  fallback list and items unseen in training can never be retrieved, so this exposes the cold-start ceiling.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from recsys.data.schema import ITEM, USER, VALUE
from recsys.evaluation.ground_truth import relevant_items, warm_relevant_items
from recsys.evaluation.metrics import macro_evaluate, ndcg_at_k, recall_at_k
from recsys.evaluation.rating_metrics import mae, rmse
from recsys.models.baselines import Baseline, BiasedMF, GlobalItemPopularity
from recsys.preprocessing.mappings import UNKNOWN
from recsys.splits.checks import cold_start_report, validate_candidate_lists


def build_rankings(model: Baseline, users: list, fallback: GlobalItemPopularity, k: int,
                   batch_size: int = 1024) -> tuple[dict, int]:
    """Top-k lists for ``users``; users unknown to ``model`` get the popularity fallback.

    Returns:
        ``(rankings, n_fallback_users)``.
    """
    idx = model.user_index(users)
    rankings: dict = {}
    known = [(u, ix) for u, ix in zip(users, idx) if ix != UNKNOWN]
    for s in range(0, len(known), batch_size):
        chunk = known[s:s + batch_size]
        lists = model.recommend(np.array([ix for _, ix in chunk]), k)
        rankings.update({u: l for (u, _), l in zip(chunk, lists)})
    cold_list = fallback.top_k_cold(k)
    n_fb = 0
    for u, ix in zip(users, idx):
        if ix == UNKNOWN:
            rankings[u] = cold_list
            n_fb += 1
    return rankings, n_fb


def evaluate_ranking(model: Baseline, fit_df: pd.DataFrame, eval_df: pd.DataFrame,
                     fallback: GlobalItemPopularity, k: int = 10, threshold: float = 4.0) -> dict:
    """Compute headline (warm) and all-relevant Recall@k / nDCG@k plus coverage and per-user vectors."""
    truth_all = relevant_items(eval_df, threshold)
    truth_warm, warm_report = warm_relevant_items(fit_df, eval_df, threshold)
    users = sorted(truth_all)
    rankings, n_fb = build_rankings(model, users, fallback, k)

    # invariants: unique, <= k, no fit-data (seen) items, inside the candidate universe
    seen = {u: set(g) for u, g in fit_df.groupby(USER)[ITEM]}
    validate_candidate_lists(rankings, seen, 0, k, catalogue=set(model.item_ids.tolist()))

    warm_users = sorted(truth_warm)
    rec = np.array([recall_at_k(rankings[u], truth_warm[u], k) for u in warm_users])
    ndc = np.array([ndcg_at_k(rankings[u], truth_warm[u], k) for u in warm_users])
    return {
        "k": k,
        "headline": macro_evaluate(rankings, truth_warm, k),
        "all_relevant": macro_evaluate(rankings, truth_all, k),
        "coverage": {**warm_report, "users_cold_fallback": n_fb, **cold_start_report(fit_df, eval_df)},
        "_per_user": {"users": warm_users, "recall": rec, "ndcg": ndc},
    }


def evaluate_rating(model: BiasedMF, eval_df: pd.DataFrame) -> dict:
    """RMSE/MAE on every eval rating (``all_rows``, cold ids use fallbacks) and on warm pairs only."""
    pred, warm = model.predict(eval_df[USER].to_numpy(), eval_df[ITEM].to_numpy())
    y = eval_df[VALUE].to_numpy(float)
    out = {"n_rows": int(len(y)), "n_warm_rows": int(warm.sum()),
           "rmse_all_rows": rmse(y, pred), "mae_all_rows": mae(y, pred)}
    if warm.any():
        out.update(rmse_warm=rmse(y[warm], pred[warm]), mae_warm=mae(y[warm], pred[warm]))
    return out


def evaluate_constant_rating(fit_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    """Reference predictor: global mean of the fit data (rating-prediction floor)."""
    mu = float(fit_df[VALUE].mean())
    y = eval_df[VALUE].to_numpy(float)
    return {"n_rows": int(len(y)), "rmse_all_rows": rmse(y, np.full(len(y), mu)),
            "mae_all_rows": mae(y, np.full(len(y), mu)), "mu": mu}
