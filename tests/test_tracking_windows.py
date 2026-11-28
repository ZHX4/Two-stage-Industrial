"""Line-ending-independent source manifest and the cross-platform memory probes."""

import hashlib
import json
from pathlib import Path

from recsys.experiments.tracking import environment_info, memory_snapshot, source_manifest, system_memory

ROOT = Path(__file__).resolve().parents[1]


def test_manifest_ignores_crlf_and_equals_the_plain_hash_of_lf_files(tmp_path):
    lf, crlf = tmp_path / "lf", tmp_path / "crlf"
    for d, eol in ((lf, b"\n"), (crlf, b"\r\n")):
        d.mkdir()
        (d / "a.py").write_bytes(eol.join([b"x = 1", b"y = 2", b""]))
    a, b = source_manifest(lf, ("*.py",)), source_manifest(crlf, ("*.py",))
    assert a["files"] == b["files"] and a["tree_sha256"] == b["tree_sha256"]
    # compatibility: manifests stored by earlier Linux runs are plain SHA-256 of LF content
    assert a["files"]["a.py"] == hashlib.sha256(b"x = 1\ny = 2\n").hexdigest()


def test_stored_phase31_manifest_still_matches_files_untouched_since_that_run():
    stored = json.loads((ROOT / "outputs/results/baselines_ml1m_phase3_1_run2/results.json").read_text(
        encoding="utf-8"))["provenance"]["source_manifest"]["files"]
    now = source_manifest()["files"]
    for name in ("src/recsys/splits/per_user.py", "src/recsys/evaluation/metrics.py",
                 "src/recsys/models/baselines/item_cf.py", "configs/baselines_ml1m.yaml"):
        assert now[name] == stored[name], name


def test_memory_and_environment_probes_report_real_values():
    p, s = memory_snapshot(), system_memory()
    assert p["rss_mb"] > 1 and p["peak_rss_mb"] >= p["rss_mb"] * 0.99
    assert 0 < s["available_gib"] <= s["total_gib"]
    env = environment_info()
    assert env["cpu_model"] and env["mem_total_gib"] > 0 and env["gpu"] and "torch" in env["packages"]
