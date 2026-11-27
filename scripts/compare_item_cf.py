"""Compare the blocked sparse Item-CF with the dense Phase 3 reference on ML-1M (per-user tie-safe train split).

Each implementation is measured in its own fresh process (fit time, recommendation time, RSS before/after
fit and peak RSS), then the top-10 lists of ALL users are compared. Output: JSON in --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

CONFIGS = [(200, 0.0), (50, 10.0), (400, 200.0)]


def measure(args) -> None:
    """Child process: fit one implementation, time it, dump top-10 lists and scores to --dump."""
    from recsys.data.adapters import get_adapter
    from recsys.experiments.tracking import memory_snapshot
    from recsys.models.baselines import ItemCF
    from recsys.models.baselines.item_cf_reference import ItemCFDenseReference
    from recsys.splits import per_user_chronological_split

    train = per_user_chronological_split(get_adapter("ml-1m", args.source).load().interactions).train
    m = ItemCFDenseReference(args.k, args.shrink) if args.impl == "dense" else ItemCF(args.k, args.shrink, block_size=args.block_size)
    before = memory_snapshot()
    t = time.perf_counter(); m.fit(train); fit_s = time.perf_counter() - t
    after = memory_snapshot()
    idx = np.arange(len(m.users)); lists = []
    t = time.perf_counter()
    for i in range(0, len(idx), 1024):
        lists += m.recommend(idx[i:i + 1024], 10)
    rec_s = time.perf_counter() - t
    sc = m.score(idx[:500])
    np.savez(args.dump, lists=np.array([l + [-1] * (10 - len(l)) for l in lists]), scores=sc)
    stored = int(m._S.nnz) if hasattr(m._S, "nnz") else int(m._S.size)
    print(json.dumps({"impl": args.impl, "k": args.k, "shrink": args.shrink, "fit_s": round(fit_s, 2),
                      "recommend_all_users_s": round(rec_s, 2), "rss_before_fit_mb": round(before["rss_mb"]),
                      "rss_after_fit_mb": round(after["rss_mb"]), "peak_rss_mb": round(memory_snapshot()["peak_rss_mb"]),
                      "peak_minus_before_mb": round(memory_snapshot()["peak_rss_mb"] - before["rss_mb"]),
                      "similarity_storage_entries": stored, "users": len(idx)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="outputs/results/phase3_1_item_cf_comparison.json")
    ap.add_argument("--mode", default="compare")
    ap.add_argument("--impl"); ap.add_argument("--k", type=int); ap.add_argument("--shrink", type=float)
    ap.add_argument("--block-size", type=int, default=512); ap.add_argument("--dump")
    a = ap.parse_args()
    if a.mode == "measure":
        return measure(a)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for k, sh in CONFIGS:
            row = {}
            for impl in ("dense", "blocked"):
                dump = f"{tmp}/{impl}_{k}_{sh}.npz"
                out = subprocess.run([sys.executable, "-I", __file__, "--mode", "measure", "--impl", impl, "--k", str(k),
                                      "--shrink", str(sh), "--source", a.source, "--dump", dump],
                                     capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
                row[impl] = json.loads(out)
            d, b = np.load(f"{tmp}/dense_{k}_{sh}.npz"), np.load(f"{tmp}/blocked_{k}_{sh}.npz")
            same = (d["lists"] == b["lists"]).all(axis=1)
            overlap = np.array([len(set(x) & set(y)) / 10 for x, y in zip(d["lists"], b["lists"])])
            row["comparison"] = {"users": int(len(same)), "identical_top10_lists": int(same.sum()),
                                 "fraction_identical": float(same.mean()), "mean_top10_set_overlap": float(overlap.mean()),
                                 "max_abs_score_difference_first_500_users": float(np.abs(d["scores"] - b["scores"]).max())}
            results.append({"k": k, "shrink": sh, **row})
            print(json.dumps(results[-1]))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
