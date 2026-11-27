"""Item-based collaborative filtering on binary positive feedback (rating >= threshold), blocked top-K."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.models.baselines.base import Baseline


class ItemCF(Baseline):
    """Item-item cosine similarity with shrinkage, computed block by block with top-k pruning.

    Definitions (identical to the Phase 3 dense implementation; computed from fit data only):
        ``H[u, i] = 1`` iff user u rated item i with rating >= threshold.
        ``sim(i, j) = co(i, j) / (sqrt(n_i * n_j) + shrink)``, ``co = H^T H``, ``n_i = co(i, i)``;
        ``sim(i, i) = 0``; ``sim = 0`` where the denominator is 0.
        Each item keeps its ``k_neighbors`` most similar items; equal similarities are ordered by
        ascending item index (stable sort), exactly as in the dense reference.
        ``score(u, i) = sum_{j in pos(u)} sim(i, j)`` over i's retained neighbours.

    Memory: only a ``block_size x n_items`` dense block exists at any time; the retained neighbours
    are stored as a CSR matrix with at most ``k_neighbors`` entries per item, so persistent memory is
    O(n_items * k) instead of O(n_items^2). Remaining limitation: each block still sorts full rows
    (time O(n_items^2 log n_items) overall), which is acceptable for ML-1M but slow for catalogues
    above ~10^5 items.
    """

    name = "item_cf"

    def __init__(self, k_neighbors: int = 50, shrink: float = 10.0, threshold: float = 4.0,
                 block_size: int = 512) -> None:
        """Args:
            k_neighbors: neighbours kept per item (>=1).
            shrink: similarity shrinkage added to the denominator (>=0).
            threshold: positive-feedback rating threshold.
            block_size: number of target items processed per block (>=1); affects memory/time only,
                never the result.
        """
        if k_neighbors < 1 or shrink < 0 or block_size < 1:
            raise ValueError("k_neighbors and block_size must be >= 1 and shrink >= 0")
        super().__init__(k_neighbors=k_neighbors, shrink=shrink, threshold=threshold)
        self.k, self.shrink, self.threshold, self.block_size = k_neighbors, shrink, threshold, block_size

    def _fit(self, u, i, r) -> None:
        pos = r >= self.threshold
        nu, ni = len(self.users), len(self.items)
        H = sparse.csr_matrix((np.ones(pos.sum()), (u[pos], i[pos])), shape=(nu, ni))
        Ht = H.T.tocsr()
        n = np.asarray(H.sum(axis=0)).ravel()  # n_i = |positive users of i| = co(i, i)
        rows, cols, vals = [], [], []
        k = min(self.k, ni - 1) if ni > 1 else 0
        for start in range(0, ni, self.block_size):
            stop = min(start + self.block_size, ni)
            co = (Ht[start:stop] @ H).toarray()              # (block, n_items) co-occurrence counts
            denom = np.sqrt(np.outer(n[start:stop], n)) + self.shrink
            S = np.divide(co, denom, out=np.zeros_like(co), where=denom > 0)
            S[np.arange(stop - start), np.arange(start, stop)] = 0.0   # no self-similarity
            if k > 0:
                order = np.argsort(-S, axis=1, kind="stable")[:, :k]   # same tie-break as the reference
                v = np.take_along_axis(S, order, axis=1)
                keep = v > 0                                           # zeros never change a score
                rr = np.repeat(np.arange(start, stop), k).reshape(-1, k)
                rows.append(rr[keep]); cols.append(order[keep]); vals.append(v[keep])
        if rows:
            S_k = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ni, ni))
        else:
            S_k = sparse.csr_matrix((ni, ni))
        self._H, self._S = H, S_k
        self.n_neighbor_entries = int(S_k.nnz)

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """``H[users] @ S^T`` with S the retained-neighbour CSR matrix (rows = target items)."""
        return (self._H[user_idx] @ self._S.T).toarray()
