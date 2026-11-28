"""Environment, timing and memory capture for reproducible experiment records."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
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


def _windows_process_memory() -> dict:
    """Working set and commit charge of this process in MiB via ``K32GetProcessMemoryInfo``."""
    import ctypes
    from ctypes import wintypes

    names = ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
             "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [(n, ctypes.c_size_t) for n in names]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    c = Counters()
    c.cb = ctypes.sizeof(c)
    if not k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {"rss_mb": c.WorkingSetSize / 2**20, "peak_rss_mb": c.PeakWorkingSetSize / 2**20,
            "commit_mb": c.PagefileUsage / 2**20, "peak_commit_mb": c.PeakPagefileUsage / 2**20}


def memory_snapshot() -> dict:
    """Current and peak resident set size of this process in MiB (None if unsupported).

    On Windows these are the working set and peak working set, plus commit charge fields.
    """
    if sys.platform == "win32":
        return _windows_process_memory()
    return {"rss_mb": _rss_mb("VmRSS"), "peak_rss_mb": _rss_mb("VmHWM")}


def system_memory() -> dict:
    """Total and available physical memory and available commit in GiB (None where unknown).

    ``commit_available_gib`` is Windows only: how much more memory a process can still commit.
    """
    out = {"total_gib": None, "available_gib": None, "commit_available_gib": None}
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                  "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]

        st = Status()
        st.dwLength = ctypes.sizeof(st)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            raise ctypes.WinError()
        out.update(total_gib=st.ullTotalPhys / 2**30, available_gib=st.ullAvailPhys / 2**30,
                   commit_available_gib=st.ullAvailPageFile / 2**30)
    elif Path("/proc/meminfo").exists():
        kb = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        out.update(total_gib=kb["MemTotal"] / 2**20, available_gib=kb["MemAvailable"] / 2**20)
    return out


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
    """SHA-256 of every source/config file plus one combined tree hash (reproducibility manifest).

    CRLF is normalised to LF before hashing, so a Windows checkout (``core.autocrlf=true``) and a Linux
    checkout of the same commit give the same hashes. Manifests stored by earlier Linux runs (LF files)
    remain directly comparable.
    """
    base = Path(root) if root else Path(__file__).resolve().parents[3]
    files = {}
    for pat in patterns:
        for p in sorted(base.glob(pat)):
            if p.is_file() and "__pycache__" not in p.parts:
                files[p.relative_to(base).as_posix()] = hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    tree = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(files.items())).encode()).hexdigest()
    return {"tree_sha256": tree, "n_files": len(files), "files": files}


def new_run_id(experiment: str, fingerprint: str) -> str:
    """Unique run id: experiment, UTC timestamp and config fingerprint."""
    import datetime
    return f"{experiment}_{datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{fingerprint}"


def _cpu_model() -> str | None:
    """CPU model name (Windows registry or /proc/cpuinfo)."""
    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        return next(l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                    if l.startswith("model name"))
    except (OSError, StopIteration):
        return None


def gpu_info() -> dict | str:
    """GPU, driver and CUDA runtime as seen by PyTorch and nvidia-smi, or a "none detected" string."""
    try:
        import torch
    except ImportError:
        return "none detected (PyTorch not installed)"
    if not torch.cuda.is_available():
        return "none detected (CUDA not available to PyTorch)"
    p = torch.cuda.get_device_properties(0)
    driver = None
    exe = shutil.which("nvidia-smi")
    if exe:
        r = subprocess.run([exe, "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20)
        driver = r.stdout.strip().splitlines()[0] if r.returncode == 0 and r.stdout.strip() else None
    return {"name": p.name, "vram_gib": round(p.total_memory / 2**30, 2), "driver": driver,
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}


def environment_info() -> dict:
    """Python, platform, package versions, CPU/RAM/GPU and git state (never secrets or paths)."""
    pkgs = {}
    for p in ("numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "PyYAML", "torch"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pkgs[p] = None
    total = system_memory()["total_gib"]
    return {"python": platform.python_version(), "platform": platform.platform(), "packages": pkgs,
            "cpu_count": os.cpu_count(), "cpu_model": _cpu_model(),
            "mem_total_gib": round(total, 1) if total else None, "gpu": gpu_info(), "git": git_state()}


def config_fingerprint(cfg: dict) -> str:
    """Short stable hash of a configuration dict."""
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]
