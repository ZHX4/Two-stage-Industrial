"""Common interface for the classical baselines.

All baselines are fitted on ONE interaction frame (the "fit data") and share the same
candidate universe: every item that occurs in the fit data. Items a user has already
interacted with in the fit data (any rating) are excluded from that user's ranking.
Nothing outside the fit frame is ever read, so leakage is impossible by construction
as long as the caller passes only permitted rows.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from recsys.data.schema import ITEM, USER, VALUE, DataValidationError
from recsys.preprocessing.mappings import UNKNOWN, IdMapper


class Baseline(ABC):
    """Abstract top-N recommender fitted on explicit-rating interactions."""

    name: str = "baseline"

    def __init__(self, **params) -> None:
        """Args: model-specific hyper-parameters (stored in ``self.params`` for logging)."""
        self.params = params
        self.users: IdMapper | None = None
        self.items: IdMapper | None = None
        self._seen: sparse.csr_matrix | None = None

    def fit(self, train: pd.DataFrame) -> "Baseline":
        """Fit mappings and the model on ``train`` only.

        Raises:
            DataValidationError: on duplicate (user, item) rows or non-finite ratings.
        """
        if train.duplicated([USER, ITEM]).any():
            raise DataValidationError("fit data contains duplicate (user, item) pairs")
        r = train[VALUE].to_numpy(dtype=float)
        if not np.isfinite(r).all():
            raise DataValidationError("fit data contains non-finite ratings")
        self.users = IdMapper(train[USER])
        self.items = IdMapper(train[ITEM])
        u = self.users.transform(train[USER], strict=True)
        i = self.items.transform(train[ITEM], strict=True)
        self._seen = sparse.csr_matrix(
            (np.ones(len(u), dtype=bool), (u, i)), shape=(len(self.users), len(self.items)))
        self._fit(u, i, r)
        return self

    @abstractmethod
    def _fit(self, u: np.ndarray, i: np.ndarray, r: np.ndarray) -> None:
        """Fit on index-encoded training interactions."""

    @abstractmethod
    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """Return a float matrix ``(len(user_idx), n_items)`` of ranking scores (higher = better)."""

    @property
    def item_ids(self) -> np.ndarray:
        """Raw item ids aligned with the columns of :meth:`score`."""
        return self.items.raw

    def user_index(self, raw_users: Sequence) -> np.ndarray:
        """Map raw user ids to indices (``UNKNOWN`` = -1 for users absent from the fit data)."""
        return self.users.transform(raw_users)

    def recommend(self, user_idx: np.ndarray, k: int) -> list[list]:
        """Top-``k`` raw item ids per user, excluding fit-data items.

        Ties are broken by ascending item index (= ascending raw id) via a stable sort, so
        output is deterministic. Lists are shorter than ``k`` only if fewer eligible items exist.
        """
        if (np.asarray(user_idx) == UNKNOWN).any():
            raise KeyError("recommend() received unknown users; route them to a fallback model")
        scores = np.asarray(self.score(user_idx), dtype=float).copy()
        seen = self._seen[user_idx].toarray()
        scores[seen] = -np.inf
        order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        out = []
        for row, ord_ in zip(scores, order):
            keep = ord_[np.isfinite(row[ord_])]
            out.append(self.item_ids[keep].tolist())
        return out
