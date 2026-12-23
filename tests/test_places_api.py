"""Server API for the 3D places: list, load into the live simulator, 3D world, sensors."""
import os

import pytest
from fastapi.testclient import TestClient

from server.app import create_app


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    app = create_app(data_dir=str(tmp_path_factory.mktemp("nexus3d")), broadcast_hz=20)
    with TestClient(app) as c:
        yield c


def test_places_list(client):
    places = client.get("/api/places").json()["places"]
    assert len(places) == 8
    wh = next(p for p in places if p["name"] == "warehouse")
    assert wh["size"] == [20, 14] and wh["title"] == "Warehouse" and "pallet" in wh["targets"]


def test_load_place_and_world3d(client):
    r = client.post("/api/sim/place", json={"name": "office", "seed": 3, "difficulty": "normal",
                                             "task": "object", "target_label": "desk_top", "camera_assist": True})
    assert r.status_code == 200
    w = r.json()
    assert w["boxes"] and w["rooms"] and w["target"]["label"] == "desk_top"
    s = client.get("/api/sim/state").json()
    assert s["world3d"] is True and s["camera_assist"] is True
    assert s["telemetry"]["max_steps"] > 400                  # longer limit on a 16 x 12 m map
    d = s["depth"]
    assert d["width"] == 80 and d["height"] == 60 and len(d["label_names"]) >= 1
    w3 = client.get("/api/sim/world3d").json()
    assert w3["world_version"] == s["world_version"] and len(w3["world"]["boxes"]) == len(w["boxes"])


def test_bad_place_is_400(client):
    assert client.post("/api/sim/place", json={"name": "castle"}).status_code == 400
    assert client.post("/api/sim/place", json={"name": "office", "difficulty": "insane"}).status_code == 400


def test_old_world_load_still_works(client):
    r = client.post("/api/scenarios/generate", json={"type": "narrow_passage", "seed": 5})
    assert r.status_code == 200 and "boxes" not in r.json().get("world", {})
    s = client.post("/api/sim/config", json={"seed": 11}).json()
    assert s["world3d"] is False and s["depth"] is None
    assert s["telemetry"]["max_steps"] == 400               # the place's longer limit is gone


def test_place_preview_for_gallery(client):
    w = client.get("/api/places/supermarket/preview").json()
    assert w["width"] == 18 and w["boxes"] and w["rooms"]
    assert client.get("/api/places/castle/preview").status_code == 404


def test_camera_assist_toggle_and_pick_start_goal(client):
    client.post("/api/sim/place", json={"name": "apartment", "seed": 2, "difficulty": "easy"})
    assert client.post("/api/sim/camera_assist", json={"enabled": True}).json() == {"camera_assist": True}
    assert client.get("/api/sim/state").json()["camera_assist"] is True
    client.post("/api/sim/camera_assist", json={"enabled": False})
    assert client.get("/api/sim/state").json()["camera_assist"] is False
    s = client.get("/api/sim/state").json()
    sx, sy = s["world"]["start"][:2]
    gx, gy = s["world"]["goal"]
    # swap start and goal: both are known-free spots in this place
    assert client.post("/api/sim/start", json={"x": gx, "y": gy}).status_code == 200
    assert client.post("/api/sim/goal", json={"x": sx, "y": sy}).status_code == 200
    s = client.get("/api/sim/state").json()
    assert s["world3d"] is True and abs(s["world"]["goal"][0] - sx) < 1e-6 and abs(s["world"]["start"][0] - gx) < 1e-6
    assert client.post("/api/sim/goal", json={"x": -1, "y": 1}).status_code == 400


def test_stream_skips_unchanged_depth(client):
    """The live stream only carries the depth images when there is a new frame (~5 Hz, not 15 Hz)."""
    client.post("/api/sim/place", json={"name": "apartment", "seed": 2, "difficulty": "easy"})
    sim = client.app.state.svc["sim"]
    full = sim.snapshot()
    seq = full["depth"]["seq"]
    assert "depth" not in sim.snapshot(skip_depth_seq=seq)
    assert sim.snapshot()["depth"]["seq"] == seq          # REST state always has it
    assert "depth" in sim.snapshot(skip_depth_seq=seq - 1)
