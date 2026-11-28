"""Independent re-computation of the test candidate recall of a finished Phase 4 run, in a separate process.

    python scripts/verify_retrieval.py outputs/results/<run_id>

Reloads the Two-Tower checkpoints from RECSYS_ARTIFACT_ROOT (hash-checked), refits Item-CF, rebuilds popularity
from raw counts, ranks candidates with its own code and computes truth and recall without the project's metric
functions. Writes verification.json into the run directory; exit code 1 if any value differs.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from recsys.data.adapters import get_adapter  # noqa: E402
from recsys.experiments.runner import make_split  # noqa: E402
from recsys.models.baselines import ItemCF  # noqa: E402
from recsys.models.two_tower import TwoTower  # noqa: E402
from recsys.utils.paths import artifact_root  # noqa: E402

TOLERANCE = 1e-9


def rank(scores: np.ndarray, item_ids: np.ndarray, seen: set, m: int) -> list:
    """Highest score first, ties by ascending item id, seen items removed."""
    order = np.lexsort((item_ids, -scores))
    return [i for i in item_ids[order].tolist() if i not in seen][:m]


def main() -> int:
    run = Path(sys.argv[1])
    result = json.loads((run / "results.json").read_text(encoding="utf-8"))
    cfg = result["config"]
    art = artifact_root() / "two_tower" / result["run_id"]
    bundle = get_adapter(cfg["dataset"], os.environ[cfg["data_source_env_var"]]).load()
    assert bundle.provenance.get("archive_sha256") == result["dataset"]["archive_sha256"], "different dataset archive"
    budgets, threshold = cfg["budgets"], cfg["positive_threshold"]
    checks, hashes = [], 0
    for key, proto in cfg["protocols"].items():
        stored = result["protocols"][key]["test"]
        for a in stored["artifacts"]:
            assert hashlib.sha256((art / a["file"]).read_bytes()).hexdigest() == a["sha256"], a["file"]
            hashes += 1
        split, _ = make_split(bundle.interactions, proto)
        fit = pd.concat([split.train, split.valid], ignore_index=True)
        items = np.sort(fit.item_id.unique())
        fit_users = set(fit.user_id)
        relevant = split.test[split.test.value >= threshold]
        relevant = relevant[relevant.user_id.isin(fit_users) & relevant.item_id.isin(set(items))]
        truth = {u: set(g) for u, g in relevant.groupby("user_id").item_id}
        users = sorted(truth)
        seen = {u: set(g) for u, g in fit.groupby("user_id").item_id}
        counts = fit[fit.value >= threshold].item_id.value_counts().reindex(items, fill_value=0).to_numpy(float)

        def recall(lists: dict, m: int) -> float:
            return float(np.mean([len(set(lists[u][:m]) & truth[u]) / len(truth[u]) for u in users]))

        def compare(name: str, run_index: int, lists: dict) -> None:
            assert all(len(set(c)) == len(c) and not set(c) & seen[u] for u, c in lists.items()), "invalid candidates"
            for m in budgets:
                old = stored["runs"][name][run_index]["ranking"]["budgets"][str(m)]["headline"]["macro_recall"]
                new = recall(lists, m)
                checks.append({"protocol": proto["name"], "model": name, "run": run_index, "budget": m,
                               "stored": old, "recomputed": new, "abs_diff": abs(old - new), "users": len(users)})

        compare("popularity", 0, {u: rank(counts, items, seen[u], max(budgets)) for u in users})

        def scored(model) -> dict:
            lists = {}
            for s in range(0, len(users), 512):
                chunk = users[s:s + 512]
                for u, row in zip(chunk, model.score(model.user_index(chunk))):
                    lists[u] = rank(row, model.item_ids, seen[u], max(budgets))
            return lists

        params = stored["runs"]["item_cf"][0]["params"]
        compare("item_cf", 0, scored(ItemCF(**params, block_size=cfg["item_cf"]["block_size"]).fit(fit)))
        for n, record in enumerate(stored["runs"]["two_tower"]):
            checkpoint = art / f"{proto['name']}_seed{record['seed']}.pt"
            model = TwoTower(bundle.items, **record["params"]).load(checkpoint, fit)
            compare("two_tower", n, scored(model))

    worst = max(c["abs_diff"] for c in checks)
    report = {"run_id": result["run_id"], "n_values": len(checks), "artifact_hashes_checked": hashes,
              "max_abs_diff": worst, "tolerance": TOLERANCE, "passed": worst <= TOLERANCE, "checks": checks}
    (run / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{len(checks)} values recomputed, {hashes} artifact hashes checked, max abs diff {worst:.3e}, "
          f"passed={report['passed']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
