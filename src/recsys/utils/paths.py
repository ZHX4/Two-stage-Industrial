"""Where data and experiment artifacts live. Nothing here is hard-coded to one machine.

Environment variables (set per machine, never committed):
    RECSYS_ML1M_PATH      path to ``ml-1m.zip`` or the extracted ``ml-1m`` directory (raw data, read-only)
    RECSYS_ARTIFACT_ROOT  directory for checkpoints, embeddings, FAISS indices and other large outputs;
                          should be OUTSIDE the Git checkout (default: ``<repo>/artifacts``, which is git-ignored)
"""

from __future__ import annotations

import os
from pathlib import Path

DATASET_ENV_VARS = {"ml-1m": "RECSYS_ML1M_PATH"}
ARTIFACT_ENV_VAR = "RECSYS_ARTIFACT_ROOT"


def repo_root() -> Path:
    """Root of the Git checkout (two levels above ``src/recsys``)."""
    return Path(__file__).resolve().parents[3]


def dataset_source(dataset: str) -> Path:
    """Resolve the raw-data path of ``dataset`` from its environment variable.

    Raises:
        KeyError: unknown dataset key.
        FileNotFoundError: variable unset or path missing (message names the variable to set).
    """
    var = DATASET_ENV_VARS[dataset]
    value = os.environ.get(var)
    if not value:
        raise FileNotFoundError(f"set environment variable {var} to the {dataset} archive or directory")
    path = Path(value).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"{var}={value} does not exist")
    return path


def artifact_root() -> Path:
    """Artifact directory from ``RECSYS_ARTIFACT_ROOT`` (default ``<repo>/artifacts``, git-ignored). Not created."""
    value = os.environ.get(ARTIFACT_ENV_VAR)
    return Path(value).expanduser() if value else repo_root() / "artifacts"


def artifact_dir(*parts: str) -> Path:
    """Create (if needed) and return a sub-directory of the artifact root, e.g. ``artifact_dir("two_tower", "run1")``."""
    d = artifact_root().joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_inside_repo(path: str | Path) -> bool:
    """True if ``path`` lies inside the Git checkout (large artifacts should not)."""
    try:
        Path(path).resolve().relative_to(repo_root())
        return True
    except ValueError:
        return False
