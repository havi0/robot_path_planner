"""Camera assist: close the 2D LiDAR's blind spots with a depth camera.

Depth points whose height lies between the floor clearance and the robot's body height are
flattened onto the floor and merged into the SAFETY scan (safety_ranges), so the shield stops
for a pallet below the scan plane or a trolley deck above it. The policy's input (`ranges`)
is never touched, so trained models are unchanged.
"""
from dataclasses import replace

import numpy as np


def merge_camera_points(reading, frame, pose, floor_clearance=0.03, body_height=0.22):
    if reading.safety_ranges is None or reading.safety_angles is None or frame is None or not len(frame.points):
        return reading
    p = frame.points
    keep = (p[:, 2] > floor_clearance) & (p[:, 2] < body_height)
    if not keep.any():
        return reading
    dx, dy = p[keep, 0] - pose.x, p[keep, 1] - pose.y
    rng = np.hypot(dx, dy)
    bearing = np.arctan2(dy, dx) - pose.theta
    ang = reading.safety_angles
    # nearest safety ray for each point (angles wrap)
    diff = np.abs((bearing[:, None] - ang[None, :] + np.pi) % (2 * np.pi) - np.pi)
    k = np.argmin(diff, axis=1)
    merged = np.array(reading.safety_ranges, dtype=np.float64, copy=True)
    merged = np.where(np.isfinite(merged), merged, np.inf)
    np.minimum.at(merged, k, np.clip(rng, 0.0, reading.max_range))
    merged = np.where(np.isinf(merged), np.nan, merged)
    return replace(reading, safety_ranges=merged)
