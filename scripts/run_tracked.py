"""Run any command as a tracked process and record its real exit code.

Usage:  python scripts/run_tracked.py --out DIR -- <command> [args...]
Writes DIR/process.json (command, pid, start/end UTC, wall seconds, exit_code, signal) and DIR/run.log
(combined stdout+stderr). Refuses to reuse a directory that already holds a process.json, so earlier
runs can never be overwritten. This wrapper exits with the child's exit code.
"""

from __future__ import annotations

import argparse
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("no command given")
    out = Path(a.out)
    if (out / "process.json").exists() or (out / "results.json").exists():
        sys.exit(f"refusing to reuse {out}: it already contains a previous run")
    out.mkdir(parents=True, exist_ok=True)
    now = lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    rec = {"command": cmd, "started_utc": now(), "status": "running"}
    t0 = time.perf_counter()
    with open(out / "run.log", "ab") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        rec["pid"] = proc.pid
        (out / "process.json").write_text(json.dumps(rec, indent=2))
        code = proc.wait()
    rec.update(status="completed" if code == 0 else "failed", ended_utc=now(), wall_seconds=round(time.perf_counter() - t0, 1),
               exit_code=code, killed_by_signal=(-code if code < 0 else None))
    (out / "process.json").write_text(json.dumps(rec, indent=2))
    sys.exit(code if code >= 0 else 128 - code)


if __name__ == "__main__":
    main()
