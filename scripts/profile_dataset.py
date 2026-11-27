"""Profile one dataset version and its splits; writes JSON to outputs/local/ (git-ignored).

Usage:  python scripts/profile_dataset.py --dataset ml-1m --source PATH_TO_ZIP_OR_DIR
Read-only with respect to the source data. Produces data statistics only, no model results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.data.adapters import get_adapter  # noqa: E402
from recsys.evaluation.ground_truth import warm_relevant_items  # noqa: E402
from recsys.splits import global_temporal_split, per_user_chronological_split  # noqa: E402
from recsys.splits.checks import (  # noqa: E402
    assert_global_time_order, assert_no_pair_overlap, assert_per_user_time_order, cold_start_report,
)


def main() -> None:
    """Load the dataset, run both split protocols with all leakage checks, dump statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="outputs/local/profile.json")
    a = ap.parse_args()

    bundle = get_adapter(a.dataset, a.source).load()
    report = {"dataset": bundle.version, "provenance": bundle.provenance}
    for name, fn, checks in (
        ("global_temporal", global_temporal_split, (assert_no_pair_overlap, assert_global_time_order)),
        ("per_user_chronological", per_user_chronological_split, (assert_no_pair_overlap, assert_per_user_time_order)),
    ):
        s = fn(bundle.interactions)
        for c in checks:
            c(s)
        entry = {"meta": s.meta, "checks_passed": [c.__name__ for c in checks]}
        for part in ("valid", "test"):
            df = getattr(s, part)
            entry[f"cold_start_{part}"] = cold_start_report(s.train, df)
            _, rep = warm_relevant_items(s.train, df)
            entry[f"warm_relevance_{part}"] = rep
        report[name] = entry
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=int))
    print(json.dumps(report, indent=2, default=int))


if __name__ == "__main__":
    main()
