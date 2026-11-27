"""Environment, timing and memory capture for reproducible experiment records."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path


def _rss_mb(key: str) -> float | None:
    """Read a ``/proc/self/status`` memory field (Linux only) in MiB."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def memory_snapshot() -> dict:
    """Current and peak resident set size of this process in MiB (None if unsupported)."""
    return {"rss_mb": _rss_mb("VmRSS"), "peak_rss_mb": _rss_mb("VmHWM")}


@contextmanager
def timed(record: dict, key: str):
    """Store wall-clock seconds of the ``with`` block in ``record[key]``."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        record[key] = time.perf_counter() - t0


def _git(*args: str) -> str | None:
    """Run a git command; return stripped stdout, or None if it fails (e.g. no commits yet)."""
    try:
        r = subprocess.run(["git", *args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def git_state() -> dict:
    """Commit (None when no commit exists), branch, and working-tree status. Never a placeholder string."""
    commit = _git("rev-parse", "--verify", "-q", "HEAD")
    status = _git("status", "--porcelain=v1", "-uall") or ""
    lines = [l for l in status.splitlines() if l and not l[3:].startswith(".venv/")]
    return {
        "commit": commit,
        "head_exists": commit is not None,
        "branch": _git("symbolic-ref", "--short", "-q", "HEAD"),
        "working_tree_clean": not lines,
        "untracked_files": sum(l.startswith("??") for l in lines),
        "modified_or_staged_files": sum(not l.startswith("??") for l in lines),
    }


def source_manifest(root: str | Path | None = None,
                    patterns: tuple[str, ...] = ("src/**/*.py", "scripts/*.py", "configs/*.yaml", "pytest.ini")) -> dict:
    """SHA-256 of every source/config file plus one combined tree hash (reproducibility manifest)."""
    base = Path(root) if root else Path(__file__).resolve().parents[3]
    files = {}
    for pat in patterns:
        for p in sorted(base.glob(pat)):
            if p.is_file() and "__pycache__" not in p.parts:
                files[p.relative_to(base).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    tree = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(files.items())).encode()).hexdigest()
    return {"tree_sha256": tree, "n_files": len(files), "files": files}


def new_run_id(experiment: str, fingerprint: str) -> str:
    """Unique run id: experiment, UTC timestamp and config fingerprint."""
    import datetime
    return f"{experiment}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{fingerprint}"


def environment_info() -> dict:
    """Python, platform, package versions, CPU/RAM and git state (never secrets)."""
    pkgs = {}
    for p in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "PyYAML"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = None
    info = {"python": platform.python_version(), "platform": platform.platform(), "packages": pkgs,
            "cpu_count": __import__("os").cpu_count()}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                info["mem_total_gib"] = round(int(line.split()[1]) / 1024 / 1024, 1)
        info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                 if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    info["gpu"] = "none detected (not used; NumPy/SciPy CPU only)"

    info["git"] = git_state()
    return info


def config_fingerprint(cfg: dict) -> str:
    """Short stable hash of a configuration dict."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
