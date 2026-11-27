"""Abstract dataset adapter and adapter registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from recsys.data.schema import DatasetBundle


class DatasetAdapter(ABC):
    """Reads one dataset *version* from raw files into a :class:`DatasetBundle`.

    Adapters never modify raw data, never assume another dataset's schema and
    must raise a clear error (not skip silently) on missing or corrupt input.
    """

    #: Dataset family and version handled by the adapter; set by subclasses.
    name: str
    version: str

    def __init__(self, source: str | Path) -> None:
        """Args:
            source: Path to the extracted dataset directory or to its archive.
        """
        self.source = Path(source)

    @abstractmethod
    def load(self) -> DatasetBundle:
        """Parse and validate the dataset; return the canonical bundle."""


_REGISTRY: dict[str, type[DatasetAdapter]] = {}


def register(key: str):
    """Class decorator adding an adapter to the registry under ``key``."""

    def deco(cls: type[DatasetAdapter]) -> type[DatasetAdapter]:
        if key in _REGISTRY:
            raise KeyError(f"adapter '{key}' already registered")
        _REGISTRY[key] = cls
        return cls

    return deco


def get_adapter(key: str, source: str | Path) -> DatasetAdapter:
    """Instantiate the adapter registered as ``key`` (e.g. ``"ml-1m"``)."""
    if key not in _REGISTRY:
        raise KeyError(f"no adapter registered for '{key}'. Available: {sorted(_REGISTRY)}")
    return _REGISTRY[key](source)


def available_adapters() -> list[str]:
    """Return the sorted list of registered adapter keys."""
    return sorted(_REGISTRY)
