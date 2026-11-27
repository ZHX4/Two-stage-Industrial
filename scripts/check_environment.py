"""Read-only environment report: Python, key packages, GPU/CUDA via PyTorch and nvidia-smi, RAM, data paths.

Usage:  python scripts/check_environment.py [--json]
Installs nothing, modifies nothing, prints no secrets. Works even if PyTorch is not installed
(it then reports that). Use it first on a new machine before any training.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "pyarrow", "PyYAML", "pytest", "torch", "faiss-cpu", "faiss-gpu",
            "lightgbm", "matplotlib", "seaborn", "jupyter"]


def _ram_gib() -> float | None:
    """Total physical RAM in GiB (Linux /proc or Windows GlobalMemoryStatusEx); None if unknown."""
    try:
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
        if sys.platform == "win32":
            import ctypes

            class MEMSTATUS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong), ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            st = MEMSTATUS()
            st.dwLength = ctypes.sizeof(MEMSTATUS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return round(st.ullTotalPhys / 1024 ** 3, 1)
    except Exception:  # noqa: BLE001 - diagnostic tool must never crash
        pass
    return None


def _nvidia_smi() -> dict:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False}
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20)
        return {"available": out.returncode == 0, "gpus": out.stdout.strip().splitlines(), "stderr": out.stderr.strip()[:200]}
    except (OSError, subprocess.SubprocessError) as e:
        return {"available": False, "error": str(e)}


def _torch() -> dict:
    try:
        import torch
    except ImportError:
        return {"installed": False}
    info = {"installed": True, "version": torch.__version__, "cuda_build": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available())}
    if info["cuda_available"]:
        p = torch.cuda.get_device_properties(0)
        info.update(device_name=p.name, vram_gib=round(p.total_memory / 1024 ** 3, 1), device_count=torch.cuda.device_count(),
                    capability=f"{p.major}.{p.minor}", cudnn=torch.backends.cudnn.version())
    return info


def collect() -> dict:
    """Gather the environment report as a dict."""
    pk = {}
    for p in PACKAGES:
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pk[p] = None
    from recsys.utils.paths import ARTIFACT_ENV_VAR, DATASET_ENV_VARS, artifact_root, is_inside_repo
    data = {}
    for key, var in DATASET_ENV_VARS.items():
        v = os.environ.get(var)
        data[key] = {"env_var": var, "set": bool(v), "exists": bool(v) and Path(v).expanduser().exists()}
    art = artifact_root()
    return {"python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(),
            "cpu_count": os.cpu_count(), "ram_gib": _ram_gib(), "packages": pk, "torch": _torch(), "nvidia_smi": _nvidia_smi(),
            "datasets": data, "artifact_root": {"env_var": ARTIFACT_ENV_VAR, "path": str(art), "inside_git_checkout": is_inside_repo(art)}}


def main(argv: list[str] | None = None) -> dict:
    """CLI entry point; prints a human-readable (or JSON) report and returns it."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    rep = collect()
    if ap.parse_args(argv).json:
        print(json.dumps(rep, indent=2))
        return rep
    t = rep["torch"]
    print(f"Python {rep['python']} on {rep['platform']}  |  CPUs {rep['cpu_count']}  |  RAM {rep['ram_gib']} GiB")
    print("Packages:", ", ".join(f"{k}={v}" for k, v in rep["packages"].items() if v) or "none")
    print("Missing :", ", ".join(k for k, v in rep["packages"].items() if not v))
    print("PyTorch :", "not installed" if not t["installed"] else
          f"{t['version']} (CUDA build {t['cuda_build']}), cuda_available={t['cuda_available']}" +
          (f", GPU {t['device_name']} {t['vram_gib']} GiB, capability {t['capability']}" if t["cuda_available"] else ""))
    print("nvidia-smi:", rep["nvidia_smi"].get("gpus") if rep["nvidia_smi"]["available"] else "not found / failed")
    for k, d in rep["datasets"].items():
        print(f"Dataset {k}: {d['env_var']} set={d['set']} exists={d['exists']}")
    a = rep["artifact_root"]
    print(f"Artifacts: {a['path']} (inside Git checkout: {a['inside_git_checkout']}; override with {a['env_var']})")
    return rep


if __name__ == "__main__":
    main()
