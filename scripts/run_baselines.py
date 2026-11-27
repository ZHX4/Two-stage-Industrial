"""Run the Phase 3 baseline experiment: python scripts/run_baselines.py --config configs/baselines_ml1m.yaml

Reads the raw archive read-only (path from --source or the env var named in the config) and writes
results.json, tables.md, the resolved config and environment info to --out.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from recsys.data.adapters import get_adapter  # noqa: E402
from recsys.experiments.reporting import render_tables  # noqa: E402
from recsys.experiments.runner import run_protocol  # noqa: E402
from recsys.experiments.tracking import (  # noqa: E402
    config_fingerprint, environment_info, git_state, memory_snapshot, new_run_id, source_manifest,
)


def main() -> None:
    """Parse arguments, run both protocols, write the result files."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--source", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--run-id", default=None, help="unique run id (default: experiment + UTC time + config fingerprint)")
    ap.add_argument("--protocols", nargs="*", default=None, help="subset of config protocol keys")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = yaml.safe_load(Path(a.config).read_text())
    source = a.source or os.environ.get(cfg["data_source_env_var"])
    if not source:
        sys.exit(f"no data source: pass --source or set {cfg['data_source_env_var']}")
    t0 = time.perf_counter()
    bundle = get_adapter(cfg["dataset"], source).load()
    fp = config_fingerprint(cfg)
    run_id = a.run_id or new_run_id(cfg["experiment"], fp)
    out = Path(a.out or f"outputs/results/{run_id}")
    if (out / "results.json").exists():
        sys.exit(f"refusing to overwrite existing results in {out}")
    out.mkdir(parents=True, exist_ok=True)
    result = {"run_id": run_id, "config": cfg, "config_fingerprint": fp, "environment": environment_info(),
              "provenance": {"git": git_state(), "source_manifest": source_manifest(), "config_file": a.config},
              "dataset": {"version": bundle.version, "archive_sha256": bundle.provenance.get("archive_sha256"),
                          "stats": bundle.provenance["stats"]}, "protocols": {}}
    for key in (a.protocols or cfg["protocols"]):
        proto = cfg["protocols"][key]
        logging.info("=== protocol %s ===", proto["name"])
        result["protocols"][key] = run_protocol(bundle.interactions, cfg, proto)
    result["total_seconds"] = time.perf_counter() - t0
    result["memory_final"] = memory_snapshot()
    (out / "results.json").write_text(json.dumps(result, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "tables.md").write_text(render_tables(result))
    print(f"written to {out}")


if __name__ == "__main__":
    main()
