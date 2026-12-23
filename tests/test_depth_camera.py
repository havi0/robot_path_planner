"""Depth camera + label image (numpy ray-box casting) for 3D worlds."""
import time

import numpy as np

from environment.world import World
from sensors.depth_camera import LABEL_PERSON, DepthCamera
from tests.test_world3d_speed import random_boxes


def _table_world():
    return World(6, 4, [], (0.5, 2, 0), (5, 2), boxes=[[1.5, 1.4, 0.70, 2.5, 2.6, 0.75]],
                 materials=["solid"], labels=["table_top"])


def test_depth_sees_table_top():
    f = DepthCamera(tilt_deg=0.0).render(_table_world(), 0.5, 2.0, 0.0)
    assert f.depth.shape == (60, 80) and f.label.shape == (60, 80)
    top = f.label[:5, 40]
    assert (top == 0).any()
    assert abs(float(f.depth[:5, 40][top == 0][0]) - 1.0) < 0.02
    assert f.label[30, 40] != 0                     # the centre row passes under the table


def test_depth_sees_person():
    w = World(6, 4, [], (0.5, 2, 0), (5, 2), movers=[[2.0, 2.0, 0, 0]], mover_radius=0.2,
              boxes=[[5, 0, 0, 5.1, 4, 2.5]], materials=["solid"], labels=["wall"])
    f = DepthCamera(tilt_deg=0.0).render(w, 0.5, 2.0, 0.0)
    assert f.label[30, 40] == LABEL_PERSON
    assert abs(float(f.depth[30, 40]) - 1.3) < 0.02


def test_depth_range_clip():
    w = World(10, 4, [], (0.5, 2, 0), (9, 2), boxes=[[0, 0, 0, 0.1, 0.1, 0.1]], materials=["solid"], labels=["x"])
    f = DepthCamera(tilt_deg=0.0).render(w, 0.5, 2.0, 0.0)
    assert np.isnan(f.depth[30, 40])                # far boundary at 9.5 m is beyond 4 m
    assert np.nanmax(f.depth) <= 4.0 and np.nanmin(f.depth) >= 0.2
    assert len(f.points) == int(np.isfinite(f.depth).sum())


def test_depth_points_on_floor_are_at_zero_height():
    w = _table_world()
    f = DepthCamera(tilt_deg=-20.0).render(w, 0.5, 2.0, 0.0)
    assert (f.points[:, 2] >= 0).all()
    assert (np.abs(f.points[:, 2]) < 1e-9).sum() > 100        # the lower rows land exactly on the floor


def test_depth_speed():
    b = random_boxes()
    w = World(20, 14, [], (0.5, 0.5, 0), (19, 13), boxes=b, materials=["solid"] * 150, labels=["box"] * 150)
    cam = DepthCamera(tilt_deg=-20.0)
    cam.render(w, 10, 7, 0)
    n, t0 = 100, time.perf_counter()
    for i in range(n):
        cam.render(w, 1 + (i % 18), 1 + (i % 12), i * 0.3)
    rate = n / (time.perf_counter() - t0)
    assert rate >= 200, f"{rate:.0f} frames/s"


def test_sees_wide_pane_right_ahead():
    """A long pane crossing the whole view, with both ends outside the field of view, is still seen."""
    from environment.world import World
    from sensors.depth_camera import DepthCamera
    w = World(6, 4, [], (1.0, 2.0, 0), (5.5, 2.0), boxes=[[1.6, 1.0, 0, 1.65, 3.0, 1.5]],
              materials=["glass"], labels=["glass_wall"])
    f = DepthCamera(tilt_deg=-20.0).render(w, 1.0, 2.0, 0.0)
    assert (f.label == 0).mean() > 0.3
