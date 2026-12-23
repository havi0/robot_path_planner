"""3D worlds: body / LiDAR views of height-aware boxes; old worlds unchanged."""
import numpy as np

from environment.world import World
from scenarios.io import world_from_dict, world_to_dict


def test_old_world_lidar_rects_is_rects():
    w = World(6, 6, [[1, 1, 2, 2]], (0.5, 0.5, 0), (5, 5))
    assert not w.has_boxes and w.lidar_rects is w.rects


def test_box_views():
    boxes = [[1, 1, 0.70, 2, 2, 0.75], [3, 3, 0, 3.1, 3.1, 0.70], [4, 1, 0, 5, 1.1, 2.0], [1, 4, 0, 1.4, 4.4, 0.10]]
    w = World(6, 6, [], (0.5, 0.5, 0), (5, 5), boxes=boxes, materials=["solid", "solid", "glass", "solid"],
              labels=["table_top", "table_leg", "glass_wall", "pallet"])
    assert w.body_box_index.tolist() == [1, 2, 3]          # table top 0.70 > body 0.22: no collision
    assert w.lidar_rects.tolist() == [[3, 3, 3.1, 3.1]]    # leg seen; glass and low pallet not
    assert w.glass_rects.tolist() == [[4, 1, 5, 1.1]]
    assert w.collides(1.2, 4.2, 0.15) and not w.collides(1.5, 1.5, 0.15)


def test_timed_rects_seen_in_3d_world():
    w = World(6, 6, [], (0.5, 0.5, 0), (5, 5), boxes=[[1, 1, 0, 2, 2, 1]], materials=["solid"], labels=["wall"],
              timed=[[3, 3, 4, 4, 0, 10]])
    assert len(w.rects) == 2 and len(w.lidar_rects) == 2
    w.advance_time(11)
    assert len(w.rects) == 1 and len(w.lidar_rects) == 1


def test_io_roundtrip_3d_and_old():
    w = World(6, 6, [], (0.5, 0.5, 0), (5, 5), boxes=[[1, 1, 0, 2, 2, 1]], materials=["glass"], labels=["glass_wall"])
    w2 = world_from_dict(world_to_dict(w))
    assert w2.has_boxes and w2.materials == ["glass"] and w2.lidar_height == 0.18
    assert np.array_equal(w2.boxes, w.boxes) and w2.labels == ["glass_wall"]
    assert "boxes" not in world_to_dict(World(6, 6, [[1, 1, 2, 2]], (0.5, 0.5, 0), (5, 5)))


# ---------- Task 2: the LiDAR sees only the scan plane ----------
from environment.geometry import raycast  # noqa: E402
from sensors.range_sensor import SimulatedRangeSensor  # noqa: E402


def _sensor():
    return SimulatedRangeSensor(24, 360, 3.0)


def _ahead(s):
    return int(np.argmin(np.abs(s.angles)))      # the beam pointing straight ahead


def test_scan_ignores_table_top_and_pallet():
    w = World(6, 3, [], (0.5, 1.5, 0), (5, 1.5),
              boxes=[[1, 1, 0.70, 2, 2, 0.75], [2.2, 1, 0, 2.8, 2, 0.15]], materials=["solid", "solid"],
              labels=["table_top", "pallet"])
    s = _sensor()
    r = s.scan(w, 0.5, 1.5, 0.0, 0.0)
    k = _ahead(s)
    assert r.ranges[k] > 2.0 and r.safety_ranges[k * 7 + 3] > 2.0     # ahead beam and its centre sub-ray


def test_glass_passes_without_rng():
    w = World(6, 3, [], (0.5, 1.5, 0), (5, 1.5),
              boxes=[[1, 0, 0, 1.05, 3, 2.5], [2, 0, 0, 2.1, 3, 2.5]], materials=["glass", "solid"],
              labels=["glass_wall", "wall"])
    s = _sensor()
    r = s.scan(w, 0.5, 1.5, 0.0, 0.0)
    assert abs(r.ranges[_ahead(s)] - 1.5) < 1e-6
    assert w.collides(1.02, 1.5, 0.15)


def test_glass_sometimes_returns_with_rng():
    w = World(6, 3, [], (0.5, 1.5, 0), (5, 1.5),
              boxes=[[1, 0, 0, 1.05, 3, 2.5]], materials=["glass"], labels=["glass_wall"])
    s = SimulatedRangeSensor(24, 360, 3.0, glass_return_prob=1.0)
    assert abs(s.scan(w, 0.5, 1.5, 0.0, 0.0, rng=np.random.default_rng(0)).ranges[_ahead(s)] - 0.5) < 1e-6


def test_old_world_scan_identical():
    from config import load_config
    from environment.world import generate_world
    cfg = load_config()
    w = generate_world(cfg.world, cfg.robot.radius, np.random.default_rng(3))
    s = _sensor()
    x, y, th = w.start
    r = s.scan(w, x, y, th, 0.0)
    ref = np.clip(raycast(x, y, s.angles + th, w.rects, w.mover_circles, w.width, w.height, 3.0), 0, 3.0)
    assert np.array_equal(r.ranges, ref)
