"""Phase 4 Stage-1 experiment (Two-Tower vs Item-CF vs Popularity candidate recall).

    python scripts/run_tracked.py --out outputs/results/<run_id> -- python scripts/run_retrieval.py
        --config configs/two_tower_ml1m.yaml --run-id <run_id> --out outputs/results/<run_id> [--smoke]

Small results go to --out; checkpoints, embeddings and id maps go to RECSYS_ARTIFACT_ROOT/two_tower/<run_id>.
Exit codes: 0 completed (smoke: all gates passed), 3 resource gate exceeded, 4 validation sanity gate failed.
An incomplete run writes partial.json (never results.json).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import yaml  # noqa: E402

from recsys.data.adapters import get_adapter  # noqa: E402
from recsys.experiments.guard import GateExceeded, ResourceGuard  # noqa: E402
from recsys.experiments.retrieval import SanityGateFailed, render_tables, run_experiment, run_smoke  # noqa: E402
from recsys.experiments.tracking import (  # noqa: E402
    config_fingerprint, environment_info, git_state, source_manifest,
)
from recsys.utils.paths import artifact_dir, is_inside_repo  # noqa: E402


def _dump(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                    encoding="utf-8")


def main() -> int:
    """Parse arguments, run the experiment or the smoke run, write results, return the exit code."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    # committed logs must not contain machine paths
    warnings.formatwarning = lambda msg, cat, filename, lineno, line=None: f"{cat.__name__} ({Path(filename).name}:{lineno}): {msg}\n"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout)
    log = logging.getLogger("run_retrieval")
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    source = a.source or os.environ.get(cfg["data_source_env_var"])
    if not source:
        sys.exit(f"no data source: pass --source or set {cfg['data_source_env_var']}")
    out = Path(a.out)
    if (out / "results.json").exists() or (out / "partial.json").exists():
        sys.exit(f"refusing to overwrite existing results in {out}")
    art = artifact_dir("two_tower", a.run_id)
    if is_inside_repo(art):
        sys.exit("set RECSYS_ARTIFACT_ROOT to a directory outside the Git checkout")
    if any(art.iterdir()):
        sys.exit(f"artifact directory for run id {a.run_id} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    guard = ResourceGuard(cfg["gates"])
    manifest = source_manifest()
    result: dict = {
        "run_id": a.run_id, "mode": "smoke" if a.smoke else "full", "config": cfg,
        "config_fingerprint": config_fingerprint(cfg), "environment": environment_info(),
        "in_virtualenv": sys.prefix != sys.base_prefix,
        "provenance": {"git": git_state(), "source_manifest": manifest, "config_file": Path(a.config).as_posix()},
        "artifact_location": f"RECSYS_ARTIFACT_ROOT/two_tower/{a.run_id}",
    }
    _dump(art / "local_meta.json", {"source": str(source), "artifact_dir": str(art), "executable": sys.executable})
    started = time.perf_counter()
    code, status = 0, "completed"
    try:
        guard.preflight()
        bundle = get_adapter(cfg["dataset"], source).load()
        result["dataset"] = {"version": bundle.version, "archive_file": Path(source).name,
                             "env_var": cfg["data_source_env_var"],
                             "archive_sha256": bundle.provenance.get("archive_sha256"), "stats": bundle.provenance["stats"]}
        if a.smoke:
            result["smoke"] = run_smoke(bundle.interactions, bundle.items, cfg, guard)
            if not result["smoke"]["passed"]:
                code, status = 3, f"smoke gates failed: {result['smoke']['gates']}"
        else:
            run_experiment(bundle.interactions, bundle.items, cfg, guard, art, result)
    except GateExceeded as e:
        code, status = 3, f"resource gate: {e}"
    except SanityGateFailed as e:
        code, status = 4, f"sanity gate: {e}"
    finally:
        guard.close()
    result.update(
        status=status, resources=guard.summary(), total_seconds=time.perf_counter() - started,
        torch_settings={"deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "mixed_precision": False},
        source_unchanged_during_run=source_manifest()["tree_sha256"] == manifest["tree_sha256"])
    complete = code == 0 or (a.smoke and "smoke" in result)
    _dump(out / ("results.json" if complete else "partial.json"), result)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    if code == 0 and not a.smoke:
        (out / "tables.md").write_text(render_tables(result), encoding="utf-8")
    log.info("status: %s (exit %s)", status, code)
    return code


if __name__ == "__main__":
    sys.exit(main())
