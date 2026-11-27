"""Canonical data representation shared by all dataset adapters.

Design rule: the *shared* schema only fixes what every interaction dataset must
have. Dataset-specific meaning (explicit rating vs. implicit event, sessions,
context, text) is carried by optional columns and by ``event_type`` so that,
for example, RetailRocket events are never forced into star ratings.

Interaction table columns
-------------------------
user_id, item_id : original raw identifiers (int or str), never re-labelled here
event_type       : str, e.g. ``"rating"`` (MovieLens), ``"view"``/``"transaction"`` (later)
value            : float; the rating for explicit feedback, NaN when the event has no value
timestamp        : int64, seconds since the Unix epoch (UTC)
session_id       : optional; absent for datasets without sessions
Any additional dataset-specific columns are preserved untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

USER = "user_id"
ITEM = "item_id"
EVENT = "event_type"
VALUE = "value"
TIME = "timestamp"
SESSION = "session_id"

REQUIRED_INTERACTION_COLUMNS = (USER, ITEM, EVENT, VALUE, TIME)


class DataValidationError(ValueError):
    """Raised when a dataset violates the documented schema or integrity checks."""


@dataclass
class DatasetBundle:
    """Everything an adapter returns for one dataset version.

    Attributes:
        name: Dataset family, e.g. ``"movielens"``.
        version: Exact version label, e.g. ``"ml-1m"``.
        interactions: Canonical interaction table (see module docstring).
        items: Item metadata keyed by ``item_id`` (may include unrated items).
        users: Optional user metadata keyed by ``user_id``.
        provenance: Source path, file hashes, sizes, encodings, README license notes.
    """

    name: str
    version: str
    interactions: pd.DataFrame
    items: pd.DataFrame
    users: pd.DataFrame | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


def validate_interactions(df: pd.DataFrame) -> None:
    """Check the canonical interaction table contract.

    Raises:
        DataValidationError: on missing columns, null keys/timestamps or a
            non-integer timestamp dtype.
    """
    missing = [c for c in REQUIRED_INTERACTION_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"interactions missing required columns: {missing}")
    for col in (USER, ITEM, EVENT, TIME):
        if df[col].isna().any():
            raise DataValidationError(f"null values in required column '{col}'")
    if not pd.api.types.is_integer_dtype(df[TIME]):
        raise DataValidationError(f"'{TIME}' must be an integer epoch-seconds column, got {df[TIME].dtype}")
    if not pd.api.types.is_float_dtype(df[VALUE]):
        raise DataValidationError(f"'{VALUE}' must be float (NaN allowed), got {df[VALUE].dtype}")
