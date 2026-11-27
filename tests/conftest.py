"""Shared synthetic fixtures. No real dataset is ever committed or required for unit tests."""

import numpy as np
import pandas as pd
import pytest

from recsys.data.schema import EVENT, ITEM, TIME, USER, VALUE


@pytest.fixture
def toy_interactions() -> pd.DataFrame:
    """200 users x 15 interactions, unique (user,item) pairs, random times and ratings 1..5."""
    rng = np.random.default_rng(0)
    rows = []
    for u in range(1, 201):
        items = rng.choice(np.arange(1, 101), size=15, replace=False)
        times = rng.integers(1_000_000, 2_000_000, size=15)
        for i, t in zip(items, times):
            rows.append((u, int(i), "rating", float(rng.integers(1, 6)), int(t)))
    return pd.DataFrame(rows, columns=[USER, ITEM, EVENT, VALUE, TIME])
