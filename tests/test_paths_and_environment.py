"""Local-machine support helpers (paths, environment report) work without PyTorch or a GPU."""

import importlib.util
import sys
from pathlib import Path

import pytest

from recsys.utils import paths

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dataset_source_requires_env_and_existing_path(monkeypatch, tmp_path):
    monkeypatch.delenv("RECSYS_ML1M_PATH", raising=False)
    with pytest.raises(FileNotFoundError, match="RECSYS_ML1M_PATH"):
        paths.dataset_source("ml-1m")
    monkeypatch.setenv("RECSYS_ML1M_PATH", str(tmp_path / "missing.zip"))
    with pytest.raises(FileNotFoundError):
        paths.dataset_source("ml-1m")
    (tmp_path / "ml-1m.zip").write_bytes(b"x")
    monkeypatch.setenv("RECSYS_ML1M_PATH", str(tmp_path / "ml-1m.zip"))
    assert paths.dataset_source("ml-1m") == tmp_path / "ml-1m.zip"
    with pytest.raises(KeyError):
        paths.dataset_source("nope")


def test_artifact_root_default_and_override(monkeypatch, tmp_path):
    monkeypatch.delenv("RECSYS_ARTIFACT_ROOT", raising=False)
    assert paths.artifact_root() == paths.repo_root() / "artifacts" and paths.is_inside_repo(paths.artifact_root())
    monkeypatch.setenv("RECSYS_ARTIFACT_ROOT", str(tmp_path / "art"))
    d = paths.artifact_dir("two_tower", "run1")
    assert d.is_dir() and d == tmp_path / "art" / "two_tower" / "run1" and not paths.is_inside_repo(d)


def test_gitignore_keeps_artifacts_out_of_git():
    text = (ROOT / ".gitignore").read_text()
    for pat in ("artifacts/", "checkpoints/", "*.pt", "*.faiss", "/data/*", "*.zip", ".venv/"):
        assert pat in text


def test_check_environment_runs_without_torch_or_gpu(capsys):
    mod = _load_script("check_environment")
    rep = mod.main([])
    out = capsys.readouterr().out
    assert "Python" in out and "PyTorch" in out and rep["python"] == sys.version.split()[0]
    assert set(rep) >= {"packages", "torch", "nvidia_smi", "datasets", "artifact_root", "ram_gib"}
    assert isinstance(rep["torch"]["installed"], bool)
    rep_json = mod.main(["--json"])
    assert "numpy" in rep_json["packages"]
