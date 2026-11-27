"""REFERENCE ONLY: the Phase 3 dense Item-CF, kept to validate the blocked implementation.

Stores the full dense item-item matrix (O(n_items^2) memory). Do not use for experiments at scale."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.models.baselines.base import Baseline


class ItemCFDenseReference(Baseline):
    """Item-item cosine similarity with shrinkage and top-k neighbour pruning.

    Definitions (all computed from fit data only):
        ``H[u, i] = 1`` iff user u rated item i with rating >= threshold.
        ``sim(i, j) = co(i, j) / (sqrt(n_i * n_j) + shrink)``, ``co = H^T H``, ``n_i = co(i, i)``.
        Each item keeps its ``k_neighbors`` most similar items (stable tie-break by index).
        ``score(u, i) = sum_{j in pos(u)} sim(i, j)`` over i's retained neighbours.
    The dense item-item matrix is O(n_items^2) memory: fine for ML-1M (~110 MB), NOT for 10M+
    (documented limitation; a sparse/blocked variant is needed there).
    """

    name = "item_cf_dense_reference"

    def __init__(self, k_neighbors: int = 50, shrink: float = 10.0, threshold: float = 4.0) -> None:
        """Args:
            k_neighbors: neighbours kept per item (>=1).
            shrink: similarity shrinkage added to the denominator (>=0).
            threshold: positive-feedback rating threshold.
        """
        if k_neighbors < 1 or shrink < 0:
            raise ValueError("k_neighbors must be >= 1 and shrink >= 0")
        super().__init__(k_neighbors=k_neighbors, shrink=shrink, threshold=threshold)
        self.k, self.shrink, self.threshold = k_neighbors, shrink, threshold

    def _fit(self, u, i, r) -> None:
        pos = r >= self.threshold
        nu, ni = len(self.users), len(self.items)
        H = sparse.csr_matrix((np.ones(pos.sum()), (u[pos], i[pos])), shape=(nu, ni))
        co = (H.T @ H).toarray()
        n = np.diag(co).copy()
        denom = np.sqrt(np.outer(n, n)) + self.shrink
        S = np.divide(co, denom, out=np.zeros_like(co), where=denom > 0)
        np.fill_diagonal(S, 0.0)
        if self.k < ni - 1:
            order = np.argsort(-S, axis=1, kind="stable")[:, self.k:]
            np.put_along_axis(S, order, 0.0, axis=1)
        self._H, self._S = H, S

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """``H[users] @ S^T``: rows of S are the retained neighbourhoods of each target item."""
        return np.asarray(self._H[user_idx] @ self._S.T)
