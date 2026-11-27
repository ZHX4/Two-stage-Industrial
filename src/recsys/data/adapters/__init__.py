"""Dataset adapters. Importing this package registers all available adapters."""

from recsys.data.adapters.base import DatasetAdapter, available_adapters, get_adapter
from recsys.data.adapters import movielens  # noqa: F401  (registers ml-1m)

__all__ = ["DatasetAdapter", "available_adapters", "get_adapter"]
