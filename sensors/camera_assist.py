"""Camera assist: close the 2D LiDAR's blind spots with a depth camera.

Depth points whose height lies between the floor clearance and the robot's body height are
flattened onto the floor and merged into the SAFETY scan (safety_ranges), so the shield stops
for a pallet below the scan plane or a trolley deck above it. The policy's input (`ranges`)
is never touched, so trained models are unchanged.
"""
from dataclasses import replace

import numpy as np


def obstacle_xy(frame, floor_clearance=0.03, body_height=0.22, people=True):
    """World (x, y) of depth points inside the robot's height band (optionally without people)."""
    p = frame.points
    keep = (p[:, 2] > floor_clearance) & (p[:, 2] < body_height)
    if not people:
        from sensors.depth_camera import LABEL_PERSON
        lbl = frame.label.ravel()[np.isfinite(frame.depth.ravel())]
        if len(lbl) == len(p):
            keep &= lbl != LABEL_PERSON
    return p[keep, :2]


def merge_camera_points(reading, frame, pose, floor_clearance=0.03, body_height=0.22, extra_xy=None):
    """extra_xy: remembered obstacle points (world x, y) from recent frames, merged the same way."""
    if reading.safety_ranges is None or reading.safety_angles is None or frame is None:
        return reading
    xy = obstacle_xy(frame, floor_clearance, body_height) if len(frame.points) else np.empty((0, 2))
    if extra_xy is not None and len(extra_xy):
        xy = np.vstack([xy, extra_xy])
    if not len(xy):
        return replace(reading, person_points=person_points(frame, pose))
    merged = _merge_xy(reading, xy, pose)
    lidar = reading.safety_ranges if reading.lidar_safety_ranges is None else reading.lidar_safety_ranges
    return replace(reading, safety_ranges=merged, lidar_safety_ranges=lidar, person_points=person_points(frame, pose))


def _ray_index(bearing, ang):
    """Index of the nearest safety ray for each bearing. Evenly spaced rays (the simulator's and
    most LiDARs'): computed directly, O(points). Otherwise: compare with every ray."""
    n = len(ang)
    if n > 1:
        step = (ang[-1] - ang[0]) / (n - 1)
        if abs(abs(step) * n - 2 * np.pi) < 1e-6 and np.allclose(np.diff(ang), step, atol=1e-9):
            return np.rint(((bearing - ang[0]) / step)).astype(np.int64) % n
    diff = np.abs((bearing[:, None] - ang[None, :] + np.pi) % (2 * np.pi) - np.pi)
    return np.argmin(diff, axis=1)


def _merge_xy(reading, xy, pose):
    """Safety ranges with world points (x, y) merged in: each ray keeps its nearest return."""
    dx, dy = xy[:, 0] - pose.x, xy[:, 1] - pose.y
    rng = np.hypot(dx, dy)
    k = _ray_index(np.arctan2(dy, dx) - pose.theta, reading.safety_angles)
    merged = np.array(reading.safety_ranges, dtype=np.float64, copy=True)
    merged = np.where(np.isfinite(merged), merged, np.inf)
    np.minimum.at(merged, k, np.clip(rng, 0.0, reading.max_range))
    return np.where(np.isinf(merged), np.nan, merged)


def person_points(frame, pose):
    """Robot-frame (x, y) of the pixels the camera labels as a person (None if there are none)."""
    from sensors.depth_camera import LABEL_PERSON
    lbl = frame.label.ravel()[np.isfinite(frame.depth.ravel())]
    p = frame.points[lbl == LABEL_PERSON] if len(lbl) == len(frame.points) else frame.points[:0]
    if not len(p):
        return None
    dx, dy = p[:, 0] - pose.x, p[:, 1] - pose.y
    c, s = np.cos(pose.theta), np.sin(pose.theta)
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy])
