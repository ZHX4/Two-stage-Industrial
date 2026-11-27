# Environment Audit — local Windows PC (ENV-VERIFY-001)

Date: 2026-11-27. Produced by Claude Code (AI-generated; to be reviewed by the students) in a local session on the team's Windows PC. Every value below comes from a command run in that session. Personal paths are written with `%USERPROFILE%` or as environment-variable names.

Git at verification time: branch `main`, `HEAD` = `origin/main` = `147585f91c5486167c10242b9bf7bee32fca45cf` (0 ahead, 0 behind after `git fetch origin`), working tree clean, remote `https://github.com/ZHX4/Two-stage-Industrial.git`.

| Item | Verified value | Verification command/source | Notes |
|---|---|---|---|
| OS / version | Windows 11 Pro 10.0.26200, 64-bit | `Get-CimInstance Win32_OperatingSystem` | |
| Execution context | Native Windows (not WSL); PowerShell and Git Bash | session | `/proc`-based scripts do not work here |
| CPU | AMD Ryzen 5 5600G, 6 cores / 12 logical | `Get-CimInstance Win32_Processor` | |
| RAM | 15.8 GiB total; **3.2 GiB free** when measured | same; `check_environment.py` | free value is a snapshot with desktop apps open |
| Free disk space | C: 46.5 GiB | `Get-PSDrive` | |
| GPU | NVIDIA GeForce RTX 3060, capability 8.6, 1 device | `nvidia-smi`, `torch.cuda.get_device_properties` | |
| VRAM | 12,288 MiB; about 1.55 GiB in use by the desktop; PyTorch saw 11,141 MiB free | `nvidia-smi`, `torch.cuda.mem_get_info` | |
| Driver / CUDA | Driver 621.40 (driver CUDA 13.5); PyTorch CUDA runtime 13.2; cuDNN 92600 | `nvidia-smi`, `torch.version.cuda`, `torch.backends.cudnn.version()` | |
| Python | 3.12.13 in `.venv` | `.venv\Scripts\python.exe --version` | cloud runs used 3.12.3 |
| Git | 2.56.0.windows.1 | `git --version` | system `core.autocrlf=true` |
| Claude Code | 2.1.332 | `claude --version` | |
| PyTorch | 2.15.0+cu132, CUDA available | `check_environment.py` | installed by the team before this session |
| NumPy / Pandas | 2.5.5 / 3.1.1 | package metadata | same as cloud reference |
| scikit-learn / SciPy | 1.9.1 / 1.18.1 | package metadata | same as cloud reference |
| FAISS | not installed | package metadata | intentionally absent (Phase 5) |
| LightGBM | not installed | package metadata | intentionally absent (Phase 6) |
| PyArrow / Polars | 26.0.1 / not installed | package metadata, `pip freeze` | |
| Matplotlib / Seaborn | 3.11.2 / not installed | package metadata | |
| Jupyter / pytest | not installed / 9.2.0 | package metadata | |

Full `pip freeze`: `requirements/environment_local_windows_20261127.txt`. `pip check`: "No broken requirements found" (exit 0). No package was installed or changed during this audit.

## Paths
| Variable | State | Notes |
|---|---|---|
| `RECSYS_ML1M_PATH` | set (user scope), file exists | `ml-1m.zip`, 5,917,549 bytes, SHA-256 `a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20` (equals `docs/DATASET_INVENTORY.md`) |
| `RECSYS_ARTIFACT_ROOT` | set (user scope), directory exists, empty | `%USERPROFILE%\Documents\recsys_artifacts`, outside the checkout |

## Checks run
| Check | Result |
|---|---|
| `python scripts/check_environment.py --json` | exit 0 |
| `python -m pytest -q -rs` with `RECSYS_ML1M_PATH` | **78 passed**, 0 skipped, 0 failed, 7.95 s, exit 0 |
| GPU computation: 2048×2048 float32 matmul on `cuda:0` against a CPU float64 reference | relative error 8.1e-07, exit 0; peak allocation 56.1 MiB |
| bf16 autocast with a backward pass on the GPU | finite gradients |
| `python scripts/profile_dataset.py --dataset ml-1m` (output written to a temporary directory) | exit 0; leakage checks passed for both protocols; both protocol sections equal the earlier local `outputs/local/profile.json` |
| Profile values, per-user tie-safe | train / valid / test = 799,023 / 100,640 / 100,546 (equals `docs/PHASE3_1_REPORT.md`) |
| Profile values, global temporal | 800,164 / 100,024 / 100,021, cuts 975,768,738 and 978,133,414 (equals earlier records) |

## Findings
1. **Source manifest differs on Windows because of line endings.** `scripts/verify_manifest.py` against `baselines_ml1m_phase3_1_run2` lists 33 of the 36 files of that run as changed (the other 3 are empty files). The cause is CRLF checkout (`core.autocrlf=true`; `git ls-files --eol` shows index LF, working tree CRLF). All **36 of 36** manifest hashes match both the committed blobs and the LF-normalised working files, so the code is unchanged. The tool reports a false difference until the manifest hashes LF-normalised content (open question Q14; no code was changed in this audit).
2. `recsys.experiments.tracking` is Linux-only for memory, RAM and CPU model, and hard-codes the GPU field to "none detected". Training records on this PC need that fixed first (Phase 4 work).
3. The booklet PDF is not present in `reference/` on this PC; requirement summaries in `docs/01` and `docs/02` were used.
4. Git identity: `user.name=ZHX4`, GitHub no-reply e-mail of that account, from the PC's global Git config; it matches the repository owner. It was not set or changed by Claude. Which student it belongs to is not recorded here, and no student contribution is claimed.

## Not verified
Sustained GPU load, temperatures and training stability; Phase 3 metrics were not re-run on this PC; other datasets; any CUDA Toolkit installation (not needed by the PyTorch wheel).

## Resource feasibility (ML-1M)
- **GPU:** 11.1 GiB free is far above the estimated need of a Two-Tower on ML-1M (arithmetic estimate in the Phase 4 plan; not measured).
- **System RAM is the tighter limit:** 3.2 GiB free at audit time against a measured 2.3 GiB peak for the full Phase 3.1 run (on Linux). Close heavy applications before long runs.
- **Disk:** sufficient for ML-1M artifacts. Larger MovieLens versions were not assessed.
