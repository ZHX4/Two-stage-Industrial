# Local Windows setup (Abed's PC: RTX 3060 12 GB, 16 GB RAM)

Everything here is run **by you on your own PC**. Nothing was or will be installed remotely and no access to your `C:` drive is assumed. All hardware facts below are what the team reported; the checks in step 4 verify them. Version numbers are intentionally not pinned here: record the real ones after your clean install (step 8).

## 1. Prerequisites
- Git for Windows; Python 3.12 (or 3.11) from python.org (the Phase 3 results were produced with 3.12.3; check that PyTorch supports your Python version on pytorch.org before using a newer one); the current NVIDIA driver for the RTX 3060.
- Do not install the full CUDA Toolkit just for PyTorch: the PyTorch pip wheels bundle the CUDA runtime. The driver is what matters.

## 2. Clone and create the environment (PowerShell)
```powershell
cd $HOME\Documents
git clone https://github.com/ZHX4/Two-stage-Industrial.git
cd Two-stage-Industrial
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```
If script execution is blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## 3. Base dependencies (Phases 1 to 3)
To reproduce the Phase 3 numbers use the exact versions that produced them:
```powershell
pip install -r requirements\environment_phase3_cloud_reference.txt
```
(or `pip install numpy pandas scipy scikit-learn pyarrow PyYAML pytest` for current versions; metrics may then differ slightly from the stored runs).

## 4. Verify the NVIDIA GPU
```powershell
nvidia-smi
```
Expected: your RTX 3060, about 12 GB, a driver version. If the command is missing or fails, fix the driver before anything else.

## 5. Install the CUDA build of PyTorch, then verify it
Open https://pytorch.org/get-started/locally/ and choose: Stable, Windows, Pip, Python, and a CUDA version that your `nvidia-smi` driver supports. Run the exact command it shows (it contains an `--index-url` for the CUDA wheels). Do not copy a version from this document. Then:
```powershell
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python scripts\check_environment.py
```
`cuda_available` must be `True` and the device name your RTX 3060. If it is `False`, you most likely installed the CPU-only wheel; uninstall torch and reinstall using the selector's CUDA command.

## 6. Dependencies for Phases 5 and 6 (NOT during Phase 4; each needs the team's approval first)
```powershell
pip install faiss-cpu lightgbm
```
To my knowledge there is no official `faiss-gpu` pip wheel for Windows; `faiss-cpu` is sufficient for the ML-1M catalogue (3,706 items) and any GPU speed-up is a later question. Verify at install time. Record the installed versions in the experiment records.

## 7. Configure data and artifact paths
Raw data stays outside Git. Point the code at your ML-1M archive (zip or extracted folder) and at a folder **outside the repository** for checkpoints, embeddings and indices:
```powershell
# current session only
$env:RECSYS_ML1M_PATH = "C:\Users\ZHX4\Downloads\Datasets\ml-1m.zip"
$env:RECSYS_ARTIFACT_ROOT = "D:\recsys_artifacts"
# persistent for your user (open a new terminal afterwards)
[Environment]::SetEnvironmentVariable("RECSYS_ML1M_PATH", "C:\Users\ZHX4\Downloads\Datasets\ml-1m.zip", "User")
[Environment]::SetEnvironmentVariable("RECSYS_ARTIFACT_ROOT", "D:\recsys_artifacts", "User")
python scripts\check_environment.py
```
Use any folder you like for `RECSYS_ARTIFACT_ROOT` (it is created on demand by `recsys.utils.paths.artifact_dir`). If it is unset, `<repo>\artifacts` is used and is git-ignored (`artifacts/`, `checkpoints/`, `embeddings/`, `faiss_index/`, `*.pt`, `*.ckpt`, `*.faiss`, `*.parquet`, `*.pkl` are all ignored). Never copy MovieLens data or checkpoints into the repository.

## 8. Verify the repository works on your machine (before Phase 4)
```powershell
python -m pytest -q
python scripts\profile_dataset.py --dataset ml-1m --source $env:RECSYS_ML1M_PATH
```
Expected: all tests pass (the real-archive test runs because `RECSYS_ML1M_PATH` is set); the profile prints 1,000,209 ratings, 6,040 users, 3,706 rated movies. Then freeze what you actually installed (this is the future `requirements.txt` input, to be reviewed, not trusted blindly):
```powershell
pip freeze | Out-File -Encoding utf8 requirements\environment_local_windows_$(Get-Date -Format yyyyMMdd).txt
```

## 9. Running experiments and saving results
- Baseline experiment (CPU, about 30 minutes): `python scripts\run_tracked.py --out outputs\results\<new_run_id> -- python scripts\run_baselines.py --config configs\baselines_ml1m.yaml --run-id <new_run_id> --out outputs\results\<new_run_id>`. Use a **new** run id; existing runs are never overwritten.
- `scripts\measure_models.py` and `scripts\compare_item_cf.py` read `/proc` for memory and only work on Linux/WSL; on Windows the memory columns of experiment runs are 0/None until a Windows memory probe is added (planned for Phase 4).
- Training artifacts go under `RECSYS_ARTIFACT_ROOT`. Only small, verified result files (JSON/Markdown tables) are committed under `outputs\results\<run_id>\`.
- Git: check the identity configured on that PC (`git config --list --show-origin | findstr user.`) and set it to your own if needed (`git config user.name "..."`, `git config user.email "..."`). A local Claude Code session commits and pushes completed, verified phases to `main` automatically under the permanent policy in `CLAUDE.md`; its commits use the PC's configured identity, carry a `Co-Authored-By: Claude` trailer and say that the work is AI-generated. Never edit authors or dates.

## 10. Running Claude Code locally
Open a terminal in the cloned repository, activate `.venv`, start `claude`, and give it the first prompt from `docs/PHASE4_LOCAL_HANDOFF.md`. On start it follows the "Session initialization" section of `CLAUDE.md` by itself (reads the documents, inspects Git, runs `scripts\check_environment.py`). A local session can see your GPU and datasets, so it can verify them itself; it still needs your approval before installing packages or starting a phase.
