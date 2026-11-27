"""Stable raw-id <-> contiguous-index mappings, fitted on TRAIN data only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np

UNKNOWN = -1


class IdMapper:
    """Bijective map from raw ids to ``0..n-1``; unseen ids map to :data:`UNKNOWN`.

    Fit on the training split only so held-out users/items are visibly cold
    instead of silently leaking into embeddings tables.
    """

    def __init__(self, raw_ids: Iterable) -> None:
        """Args:
            raw_ids: raw ids (duplicates allowed). Order is made deterministic by sorting.
        """
        self.raw = np.unique(np.asarray(list(raw_ids) if not hasattr(raw_ids, "__array__") else raw_ids))
        self._index = {v.item() if hasattr(v, "item") else v: i for i, v in enumerate(self.raw)}

    def __len__(self) -> int:
        return len(self.raw)

    def __contains__(self, raw_id) -> bool:
        return raw_id in self._index

    def transform(self, raw_ids: Iterable, strict: bool = False) -> np.ndarray:
        """Map raw ids to indices; unknown ids give :data:`UNKNOWN` (or raise if ``strict``)."""
        out = np.fromiter((self._index.get(x, UNKNOWN) for x in raw_ids), dtype=np.int64)
        if strict and (out == UNKNOWN).any():
            raise KeyError("unknown ids encountered in strict transform")
        return out

    def inverse(self, indices: Iterable[int]) -> list:
        """Map indices back to raw ids."""
        return [self.raw[i].item() for i in indices]

    def save(self, path: str | Path) -> None:
        """Persist the mapping as JSON (to be stored beside model/index artifacts)."""
        Path(path).write_text(json.dumps({"raw_ids": [v.item() for v in self.raw]}))

    @classmethod
    def load(cls, path: str | Path) -> "IdMapper":
        """Load a mapping written by :meth:`save`."""
        return cls(json.loads(Path(path).read_text())["raw_ids"])
