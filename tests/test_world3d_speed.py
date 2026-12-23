"""Speed budget for 3D worlds: LiDAR-only simulation >= 2,000 scans/s with 150 boxes."""
import time

import numpy as np

from environment.world import World
from sensors.range_sensor import SimulatedRangeSensor


def random_boxes(n=150, w=20.0, h=14.0, seed=0):
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, w - 1, n), rng.uniform(0, h - 1, n)
    sx, sy = rng.uniform(0.05, 1.0, n), rng.uniform(0.05, 1.0, n)
    z0 = rng.choice([0.0, 0.0, 0.0, 0.7], n)
    z1 = z0 + rng.uniform(0.1, 1.5, n)
    return np.column_stack([x, y, z0, x + sx, y + sy, z1])


def test_lidar_speed_150_boxes():
    b = random_boxes()
    w = World(20, 14, [], (0.5, 0.5, 0), (19, 13), boxes=b, materials=["solid"] * 140 + ["glass"] * 10,
              labels=["box"] * 150)
    s = SimulatedRangeSensor(24, 360, 3.0, noise_std=0.01)
    rng = np.random.default_rng(0)
    s.scan(w, 10, 7, 0, 0, rng)
    n, t0 = 400, time.perf_counter()
    for i in range(n):
        s.scan(w, 1 + (i % 18), 1 + (i % 12), i * 0.1, 0, rng)
    rate = n / (time.perf_counter() - t0)
    assert rate >= 2000, f"{rate:.0f} scans/s"
