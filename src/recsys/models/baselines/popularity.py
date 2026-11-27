"""Global Item Popularity (approved decision Q09): count of positive training interactions."""

from __future__ import annotations

import numpy as np

from recsys.models.baselines.base import Baseline


class GlobalItemPopularity(Baseline):
    """``Popularity(item) = #{training interactions with rating >= threshold}``.

    Non-personalised; per-user lists differ only through seen-item exclusion.
    """

    name = "popularity"

    def __init__(self, threshold: float = 4.0) -> None:
        """Args: threshold: rating at or above which an interaction counts as positive."""
        super().__init__(threshold=threshold)
        self.threshold = threshold
        self._counts: np.ndarray | None = None

    def _fit(self, u, i, r) -> None:
        pos = r >= self.threshold
        self._counts = np.bincount(i[pos], minlength=len(self.items)).astype(float)

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """Same popularity vector for every user."""
        return np.tile(self._counts, (len(user_idx), 1))

    def top_k_cold(self, k: int) -> list:
        """Top-k most popular items with no exclusion (fallback list for users without history)."""
        order = np.argsort(-self._counts, kind="stable")[:k]
        return self.item_ids[order].tolist()


class RandomBaseline(Baseline):
    """Sanity floor: uniformly random scores (seeded). Not a scientific baseline."""

    name = "random"

    def __init__(self, seed: int = 42) -> None:
        super().__init__(seed=seed)
        self.seed = seed

    def _fit(self, u, i, r) -> None:
        self._rng = np.random.default_rng(self.seed)

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        return self._rng.random((len(user_idx), len(self.items)))
