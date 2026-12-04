"""Moving-obstacle tracker for the predictive safety shield (LiDAR only, no map, no pose).

Each control period:
  1. cluster the scan points (robot frame) by angular order, splitting at gaps > cluster_gap;
  2. keep compact clusters (chord <= max_extent, >= min_points) as candidate movers;
  3. move last period's tracks into the current robot frame using the robot's own executed
     motion (v, w over dt) - so a static obstacle does not appear to move when the robot does;
  4. associate clusters with predicted tracks (nearest centroid within assoc_dist) and estimate
     velocity = displacement / dt, smoothed;
  5. a track is "moving" once its speed has exceeded min_speed in `confirm` consecutive periods.

Moving tracks carry their current points and velocity, so the shield can predict where those
points will be at any time t (constant-velocity model over a short horizon).
"""
import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Track:
    centroid: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    hits: int = 0
    age: int = 0

    @property
    def speed(self):
        return float(np.hypot(*self.velocity))


def ego_transform(v, w, dt):
    """(dx, dy, dth) of the robot over dt in its previous frame (unicycle, exact arc)."""
    if abs(w) < 1e-6:
        return v * dt, 0.0, 0.0
    th = w * dt
    return v / w * math.sin(th), v / w * (1 - math.cos(th)), th


def to_new_frame(xy, ego):
    dx, dy, th = ego
    c, s = math.cos(-th), math.sin(-th)
    p = np.asarray(xy, dtype=float) - np.array([dx, dy])
    return p @ np.array([[c, s], [-s, c]])


def rotate(vec, th):
    c, s = math.cos(-th), math.sin(-th)
    return np.asarray(vec, dtype=float) @ np.array([[c, s], [-s, c]])


class MotionTracker:
    def __init__(self, cluster_gap=0.15, max_extent=0.7, min_points=3, assoc_dist=0.35,
                 min_speed=0.08, max_speed=1.5, confirm=2, smoothing=0.5):
        self.cluster_gap, self.max_extent, self.min_points = cluster_gap, max_extent, min_points
        self.assoc_dist, self.min_speed, self.max_speed = assoc_dist, min_speed, max_speed
        self.confirm, self.smoothing = confirm, smoothing
        self.reset()

    def reset(self):
        self.tracks = []

    def clusters(self, pts):
        """Split points ordered by angle at gaps > cluster_gap; joins the cluster across +-pi."""
        if len(pts) == 0:
            return []
        order = np.argsort(np.arctan2(pts[:, 1], pts[:, 0]))
        p = pts[order]
        gaps = np.hypot(*np.diff(p, axis=0).T) > self.cluster_gap
        cuts = np.flatnonzero(gaps) + 1
        groups = np.split(p, cuts)
        if len(groups) > 1 and np.hypot(*(groups[0][0] - groups[-1][-1])) <= self.cluster_gap:
            groups = [np.vstack([groups[-1], groups[0]])] + groups[1:-1]
        return groups

    def update(self, pts, executed_v, executed_w, dt):
        """pts: (N, 2) obstacle points in the CURRENT robot frame. executed_v/w: the command the
        robot executed during the last dt. Returns the list of confirmed moving tracks."""
        ego = ego_transform(executed_v, executed_w, dt)
        cands = [g for g in self.clusters(np.asarray(pts, dtype=float).reshape(-1, 2))
                 if len(g) >= self.min_points and np.hypot(*(g[0] - g[-1])) <= self.max_extent]
        # previous tracks, predicted forward and expressed in the current frame
        prev = []
        for t in self.tracks:
            c = to_new_frame(t.centroid + t.velocity * dt, ego)
            prev.append((t, c, rotate(t.velocity, ego[2])))
        used, new_tracks = set(), []
        for g in cands:
            c = g.mean(axis=0)
            best, bd = None, self.assoc_dist
            for i, (t, pc, _) in enumerate(prev):
                d = float(np.hypot(*(c - pc)))
                if i not in used and d < bd:
                    best, bd = i, d
            if best is None:
                new_tracks.append(Track(c, points=g))
                continue
            used.add(best)
            t, pc, pv = prev[best]
            raw = pv + (c - pc) / max(dt, 1e-3)                  # predicted velocity + correction
            vel = self.smoothing * pv + (1 - self.smoothing) * raw if t.age else raw
            sp = float(np.hypot(*vel))
            hits = t.hits + 1 if self.min_speed <= sp <= self.max_speed else 0
            new_tracks.append(Track(c, vel, g, hits, t.age + 1))
        self.tracks = new_tracks
        return [t for t in self.tracks if t.hits >= self.confirm]
