"""Presentation demo endpoints: side-by-side run and results summary."""
import os
import sys
import warnings

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from fastapi.testclient import TestClient  # noqa: E402

from server.app import create_app  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app = create_app(data_dir=str(tmp_path_factory.mktemp("nexus")), broadcast_hz=20)
    with TestClient(app) as c:
        yield c


def test_side_by_side_runs_both_variants_on_one_map(client):
    r = client.post("/api/demo/side_by_side", json={"kind": "u_trap", "seed": 7000000, "find_contrast": False})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["kind"] == "u_trap" and d["seed"] == 7000000
    assert set(d["runs"]) == {"raw", "safe"}
    for run in d["runs"].values():
        n = run["steps"]
        assert run["outcome"] in ("success", "collision", "timeout")
        assert len(run["x"]) == len(run["y"]) == len(run["theta"]) == len(run["movers"]) == n + 1
        assert len(run["shield"]) == n
    assert d["runs"]["raw"]["interventions"] == 0          # raw policy: shield is off
    assert d["world"]["rects"] and len(d["world"]["goal"]) == 2


def test_side_by_side_rejects_unknown_kind(client):
    r = client.post("/api/demo/side_by_side", json={"kind": "volcano"})
    assert r.status_code == 400


def test_summary_reads_saved_results(client):
    d = client.get("/api/demo/summary").json()
    assert d["route_guide"]["all"]["success_on"] > d["route_guide"]["all"]["success_off"]
    assert any(r["key"] == "baseline" for r in d["ablation"]["rows"])
    assert d["moving"]["moving"]
