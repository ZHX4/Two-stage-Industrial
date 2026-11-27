"""Isolated fit/inference time and memory for the selected baseline configurations (ML-1M, tie-safe per-user train split).

Every model runs in its own fresh process. 'peak_minus_before_mb' = process peak RSS minus RSS right before fit
(the loaded dataset is excluded). Writes JSON to --out.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MODELS = {
    "popularity": ("GlobalItemPopularity", {"threshold": 4.0}),
    "item_cf_blocked_k400_s0": ("ItemCF", {"k_neighbors": 400, "shrink": 0.0}),
    "item_cf_blocked_k400_s200": ("ItemCF", {"k_neighbors": 400, "shrink": 200.0}),
    "item_cf_dense_reference_k400_s0": ("ItemCFDenseReference", {"k_neighbors": 400, "shrink": 0.0}),
    "bmf_f8_reg0.05_25sweeps": ("BiasedMF", {"n_factors": 8, "reg": 0.05, "n_iters": 25}),
    "bmf_f128_reg0.05_7sweeps": ("BiasedMF", {"n_factors": 128, "reg": 0.05, "n_iters": 7}),
    "bmf_f128_reg0.1_11sweeps": ("BiasedMF", {"n_factors": 128, "reg": 0.1, "n_iters": 11}),
}


def child(name: str, source: str) -> None:
    """Fit one model, time fit and top-10 recommendation for all users, print one JSON line."""
    import numpy as np
    from recsys.data.adapters import get_adapter
    from recsys.experiments.tracking import memory_snapshot
    from recsys.models import baselines as B
    from recsys.models.baselines.item_cf_reference import ItemCFDenseReference
    from recsys.splits import per_user_chronological_split

    train = per_user_chronological_split(get_adapter("ml-1m", source).load().interactions).train
    cls, params = MODELS[name]
    m = (ItemCFDenseReference if cls == "ItemCFDenseReference" else getattr(B, cls))(**params)
    before = memory_snapshot()["rss_mb"]
    t = time.perf_counter(); m.fit(train); fit_s = time.perf_counter() - t
    idx = np.arange(len(m.users)); t = time.perf_counter()
    for i in range(0, len(idx), 1024):
        m.recommend(idx[i:i + 1024], 10)
    rec_s = time.perf_counter() - t
    peak = memory_snapshot()["peak_rss_mb"]
    print(json.dumps({"model": name, "fit_s": round(fit_s, 1), "recommend_all_users_s": round(rec_s, 2),
                      "ms_per_user": round(1000 * rec_s / len(idx), 3), "users": len(idx), "rss_before_fit_mb": round(before),
                      "peak_rss_mb": round(peak), "peak_minus_before_mb": round(peak - before)}))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default="outputs/results/phase3_1_measurements.json")
    ap.add_argument("--child")
    a = ap.parse_args()
    if a.child:
        return child(a.child, a.source)
    res = []
    for name in MODELS:
        line = subprocess.run([sys.executable, "-I", __file__, "--source", a.source, "--child", name],
                              capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
        res.append(json.loads(line)); print(line)
    Path(a.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
