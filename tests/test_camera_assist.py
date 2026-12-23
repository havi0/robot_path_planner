"""Camera assist: depth points inside the robot's height feed the safety view, never the policy."""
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
