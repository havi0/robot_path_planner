"""Benchmark across the 3D places: LiDAR only vs LiDAR + camera assist, collisions split by blind spot."""
import json
import os

import pytest

MODEL = "models/dqn.pt"


@pytest.mark.skipif(not os.path.exists(MODEL), reason="no trained model")
def test_benchmark_tiny(tmp_path):
    from evaluation.worlds_benchmark import main
    out = tmp_path / "worlds.json"
    main(["--seeds", "1", "--places", "apartment", "--difficulties", "easy", "normal", "--workers", "1", "--out", str(out)])
    doc = json.loads(out.read_text())
    conds = {r["condition"] for r in doc["rows"]}
    assert conds == {"lidar", "lidar+camera"}
    assert len(doc["rows"]) == 4
    for r in doc["rows"]:
        assert r["n"] == 1
        assert 0 <= r["success_ci"][0] <= r["success"] <= r["success_ci"][1] <= 1
        assert r["seen"] + sum(r["blind_spot"].values()) == round(r["collision"] * r["n"])
    for c in ("lidar", "lidar+camera"):
        s = doc["summary"][c]
        assert s["n"] == 2 and 0 <= s["success"] <= 1 and set(s["blind_spot"]) == {"above", "below", "glass"}


def test_summary_reads_worlds_json(tmp_path):
    from server.demo import results_summary
    (tmp_path / "results").mkdir()
    doc = {"config": {"seeds": 3}, "rows": [],
           "summary": {"lidar": {"n": 10, "success": 0.5, "success_ci": [0.2, 0.8], "collision": 0.4, "collision_ci": [0.1, 0.7],
                                 "timeout": 0.1, "seen": 1, "blind_spot": {"above": 1, "below": 2, "glass": 0}},
                       "lidar+camera": {"n": 10, "success": 0.8, "success_ci": [0.5, 0.95], "collision": 0.1, "collision_ci": [0.02, 0.4],
                                        "timeout": 0.1, "seen": 1, "blind_spot": {"above": 0, "below": 0, "glass": 0}}}}
    (tmp_path / "results" / "worlds.json").write_text(json.dumps(doc))
    w = results_summary(str(tmp_path))["worlds"]
    assert w["lidar"]["success"] == 0.5 and w["camera"]["success"] == 0.8
    assert w["lidar"]["blind"] == 3 and w["camera"]["blind"] == 0 and w["episodes"] == 10
