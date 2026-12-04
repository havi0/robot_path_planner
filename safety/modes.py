"""Named safety-shield settings, shared by the studio's simulation and hardware pages.

    improved   moving-obstacle tracking, sustained evasion, checks every 0.125 s (config default)
    original   the first moving-obstacle shield: one-step evasion, checks every 0.25 s
    basic      static obstacles only (no moving-obstacle tracking), checks every 0.25 s

See results/moving_obstacles_shield.md for how they compare.
"""
import math

import numpy as np

NEAR_M = 2.0      # tracks within this distance are counted as "nearby" in the UI (as sensor.mover_range)

MODES = {
    "improved": {
        "label": "Moving obstacles (improved)",
        "detail": "Tracks moving obstacles, plans escapes ahead and keeps to them, checks every 0.125 s. "
                  "Benchmark: 3.1% collisions with 1-3 movers.",
        "safety": {"predictive": True, "evasive": True, "evasion_mode": "sustained",
                   "evasive_reverse_speed": 0.25, "substeps": 2},
    },
    "original": {
        "label": "Moving obstacles (original)",
        "detail": "Tracks moving obstacles; one-step escape, checks every 0.25 s. Benchmark: 6.8% collisions.",
        "safety": {"predictive": True, "evasive": True, "evasion_mode": "step",
                   "evasive_reverse_speed": 0.15, "substeps": 1},
    },
    "basic": {
        "label": "Static obstacles only",
        "detail": "Blocks motion into what the LiDAR sees right now; does not predict moving obstacles.",
        "safety": {"predictive": False, "substeps": 1},
    },
}
DEFAULT_SIM = "improved"


def apply_mode(safety_cfg, mode):
    if mode not in MODES:
        raise ValueError(f"unknown shield mode {mode!r}; use one of {list(MODES)}")
    for k, v in MODES[mode]["safety"].items():
        safety_cfg[k] = v


def public_modes():
    return [{"id": k, "label": m["label"], "detail": m["detail"]} for k, m in MODES.items()]


def tracked_movers(safety, pose):
    """Moving obstacles the shield is currently tracking, in world coordinates, for display:
    [{x, y, vx, vy, dist}] (dist = nearest tracked point from the robot centre, m). Empty without
    predictive mode. Far tracks are often wall edges at the limit of the LiDAR's range that look
    like they move; the UI shows them faintly (see NEAR_M)."""
    if safety is None or pose is None or not getattr(safety, "moving", None):
        return []
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    out = []
    for t in safety.moving:
        (cx, cy), (vx, vy) = t.centroid, t.velocity
        d = float(np.hypot(t.points[:, 0], t.points[:, 1]).min()) if len(t.points) else math.hypot(cx, cy)
        out.append({"x": round(pose.x + c * cx - s * cy, 4), "y": round(pose.y + s * cx + c * cy, 4),
                    "vx": round(c * vx - s * vy, 4), "vy": round(s * vx + c * vy, 4), "dist": round(d, 3)})
    return out
