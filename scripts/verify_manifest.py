"""Compare the source files of the current checkout with the manifest stored in a result's results.json.

Usage:  python scripts/verify_manifest.py outputs/results/<run_id>/results.json
Prints files that changed, were added or were removed since the run, so a result can be tied to code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.experiments.tracking import source_manifest  # noqa: E402


def main() -> None:
    old = json.loads(Path(sys.argv[1]).read_text())["provenance"]["source_manifest"]
    new = source_manifest()
    print("changed:", [f for f in old["files"] if f in new["files"] and new["files"][f] != old["files"][f]])
    print("added  :", [f for f in new["files"] if f not in old["files"]])
    print("removed:", [f for f in old["files"] if f not in new["files"]])
    print("identical tree:", old["tree_sha256"] == new["tree_sha256"])


if __name__ == "__main__":
    main()
