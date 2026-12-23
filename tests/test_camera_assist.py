"""Camera assist: depth points inside the robot's height feed the safety view, never the policy."""
import math

import numpy as np

from backends.simulation_backend import SimulationBackend
from config import load_config
from environment.world import World
from sensors.camera_assist import merge_camera_points
from sensors.depth_camera import DepthCamera
from sensors.range_sensor import SimulatedRangeSensor
from sensors.types import Pose

CAM = DepthCamera(tilt_deg=-20.0)
SENSOR = SimulatedRangeSensor(24, 360, 3.0)


def _ahead_sub(reading):
    return int(np.argmin(np.abs(reading.safety_angles)))


def _merge(world):
    r = SENSOR.scan(world, 0.5, 1.5, 0.0, 0.0)
    f = CAM.render(world, 0.5, 1.5, 0.0)
    return r, merge_camera_points(r, f, Pose(0.5, 1.5, 0.0))


def test_assist_sees_pallet():
    w = World(6, 3, [], (0.5, 1.5, 0), (5.5, 1.5), boxes=[[1.3, 1.0, 0, 2.5, 1.8, 0.144]],
              materials=["solid"], labels=["pallet"])
    r, m = _merge(w)
    k = _ahead_sub(r)
    assert r.safety_ranges[k] > 2.0
    assert abs(m.safety_ranges[k] - 0.8) < 0.1
    assert np.array_equal(r.ranges, m.ranges) and m.ranges is not None


def test_assist_ignores_floor_and_table_top():
    # arena walls far beyond the camera's 4 m, so only the floor and the table top are in view
    w = World(12, 12, [], (6, 6, 0), (11, 6), boxes=[[6.8, 5.5, 0.71, 8.0, 6.5, 0.75]],
              materials=["solid"], labels=["table_top"])
    r = SENSOR.scan(w, 6, 6, 0.0, 0.0)
    m = merge_camera_points(r, CAM.render(w, 6, 6, 0.0), Pose(6, 6, 0.0))
    assert np.array_equal(np.nan_to_num(r.safety_ranges), np.nan_to_num(m.safety_ranges))


def test_assist_off_by_default():
    assert SimulationBackend(load_config()).camera_assist is False


def test_backend_assist_on_lowers_safety_ranges():
    w = World(6, 3, [], (0.5, 1.5, 0), (5.5, 1.5), boxes=[[1.3, 1.0, 0, 2.5, 1.8, 0.144]],
              materials=["solid"], labels=["pallet"])
    b = SimulationBackend(load_config())
    b.new_episode(map_seed=1, world=w)
    b.state.theta = 0.0
    off = b.read_sensors()
    b.camera_assist = True
    on = b.read_sensors()
    k = _ahead_sub(off)
    assert on.safety_ranges[k] < off.safety_ranges[k] - 1.0
    assert b.last_depth is not None and b.last_depth.depth.shape == (60, 80)


def test_assist_keeps_lidar_scan_for_mover_tracking():
    """Camera points block motion but never reach the moving-obstacle tracker: the camera's narrow,
    shifting view would make furniture look like it moves and spoil the people tracks."""
    from safety.safety_layer import SafetyLayer
    w = World(6, 3, [], (0.5, 1.5, 0), (5.5, 1.5), boxes=[[1.3, 1.0, 0, 2.5, 1.8, 0.144]],
              materials=["solid"], labels=["pallet"])
    r, m = _merge(w)
    assert np.array_equal(np.nan_to_num(m.lidar_safety_ranges), np.nan_to_num(r.safety_ranges))
    assert np.allclose(SafetyLayer._points(m), SafetyLayer._points(r))


def test_camera_remembers_glass_after_turning_away():
    """A pane seen ahead stays in the safety view for a few seconds after the robot turns away
    (the camera only looks forward; the LiDAR never sees glass)."""
    w = World(6, 4, [], (1.0, 2.0, 0), (5.5, 2.0), boxes=[[1.6, 1.0, 0, 1.65, 3.0, 1.5]],
              materials=["glass"], labels=["glass_wall"])
    b = SimulationBackend(load_config())
    b.new_episode(map_seed=1, world=w)
    b.camera_assist = True
    b.state.theta = 0.0
    b.read_sensors()                       # sees the pane 0.6 m ahead
    b.state.theta = math.pi / 2             # turn left: pane now on the right, outside the camera view
    b.sim_time += 0.5
    r = b.read_sensors()
    right = int(np.argmin(np.abs(r.safety_angles + math.pi / 2)))
    assert r.safety_ranges[right] < 0.8
    b.sim_time += 5.0                       # memory fades
    r = b.read_sensors()
    assert not (r.safety_ranges[right] < 0.8)


def test_camera_memory_cleared_on_new_episode():
    w = World(6, 4, [], (1.0, 2.0, 0), (5.5, 2.0), boxes=[[1.6, 1.0, 0, 1.65, 3.0, 1.5]],
              materials=["glass"], labels=["glass_wall"])
    b = SimulationBackend(load_config())
    b.new_episode(map_seed=1, world=w)
    b.camera_assist = True
    b.read_sensors()
    assert b._cam_mem
    b.new_episode(map_seed=2, world=w)
    assert not b._cam_mem


def test_fast_merge_matches_brute_force():
    """Evenly spaced safety rays: each point's ray is computed directly, same result as checking every ray."""
    from sensors.types import SensorReading
    rng = np.random.default_rng(4)
    sa = SimulationBackend(load_config()).sensor.safety_angles
    sr = rng.uniform(0.3, 3.0, len(sa))
    sr[::17] = np.nan
    reading = SensorReading(np.full(24, 3.0), np.linspace(-np.pi, np.pi, 24, endpoint=False), 3.0, 0.0,
                            safety_ranges=sr, safety_angles=sa)
    pose = Pose(2.0, 1.5, 0.7)
    xy = np.column_stack([rng.uniform(0, 4, 3000), rng.uniform(0, 3, 3000)])
    from sensors.camera_assist import _merge_xy
    got = _merge_xy(reading, xy, pose)
    # brute force reference
    rr = np.hypot(xy[:, 0] - pose.x, xy[:, 1] - pose.y)
    bearing = np.arctan2(xy[:, 1] - pose.y, xy[:, 0] - pose.x) - pose.theta
    k = np.argmin(np.abs((bearing[:, None] - sa[None, :] + np.pi) % (2 * np.pi) - np.pi), axis=1)
    ref = np.where(np.isfinite(sr), sr, np.inf)
    np.minimum.at(ref, k, np.clip(rr, 0.0, 3.0))
    ref = np.where(np.isinf(ref), np.nan, ref)
    assert np.allclose(np.nan_to_num(got, nan=-1), np.nan_to_num(ref, nan=-1))
