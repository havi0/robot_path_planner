"""Observation builder shared by simulation and hardware.

Observation vector (float32), all values roughly in [-1, 1]:
    [0 : N]   normalised range per beam        (range / max_range)
    [N]       distance to goal                 (dist / max_goal_dist, clipped to 1)
    [N+1]     sin(goal bearing)                 bearing = goal direction relative to robot heading
    [N+2]     cos(goal bearing)
    [N+3]     last linear command              (v / max_linear)
    [N+4]     last angular command             (w / max_angular)
    [N+5 : ]  optional moving-obstacle features (mover_slots K > 0), 6 per slot, nearest first:
              present, distance / mover_range, sin(bearing), cos(bearing), vx / v_ref, vy / v_ref
              (robot frame), only movers whose nearest point is within mover_range (default 2 m)
              and confirmed moving for mover_confirm scans: at the edge of LiDAR range, walls sliding
              in and out of view look like movers (33% false alarms at 3 m, 2% at 2 m). Movers come from the same LiDAR-only tracker as the predictive shield
              (safety/motion_tracker.py), so the features are computed identically on hardware.
              Empty slots are [0, 1, 0, 1, 0, 0].

Everything is expressed in the robot's own frame, so the same policy can be
fed from a simulator or from real odometry + LiDAR.
"""
import math

import numpy as np

from sensors.processing import fill_invalid, wrap_angle


class ObservationBuilder:
    MOVER_FEATURES = 6
    EMPTY_SLOT = (0.0, 1.0, 0.0, 1.0, 0.0, 0.0)

    def __init__(self, num_beams, max_range, max_goal_dist, max_linear, max_angular, sector_min=False,
                 mover_slots=0, control_dt=0.25, mover_speed_ref=0.5,
                 mover_range=2.0, mover_confirm=3):
        self.num_beams = num_beams
        self.max_range = max_range
        self.max_goal_dist = max_goal_dist
        self.max_linear = max_linear
        self.max_angular = max_angular
        self.sector_min = sector_min
        self.mover_slots = int(mover_slots or 0)
        self.control_dt = control_dt
        self.mover_speed_ref = mover_speed_ref
        self.mover_range = mover_range
        self.tracker = None
        if self.mover_slots:
            from safety.motion_tracker import MotionTracker
            self.tracker = MotionTracker(confirm=mover_confirm)

    @property
    def dim(self):
        return self.num_beams + 5 + self.MOVER_FEATURES * self.mover_slots

    def reset(self):
        """Start of an episode: forget tracked movers."""
        if self.tracker is not None:
            self.tracker.reset()

    def mover_features(self, reading, last_cmd):
        from safety.safety_layer import SafetyLayer
        movers = self.tracker.update(SafetyLayer._points(reading), last_cmd.v, last_cmd.w, self.control_dt)
        near = []
        for t in movers:
            d = float(np.hypot(t.points[:, 0], t.points[:, 1]).min()) if len(t.points) else float(np.hypot(*t.centroid))
            if d <= self.mover_range:
                near.append((d, t))
        near = sorted(near, key=lambda x: x[0])[: self.mover_slots]
        out = []
        for d, t in near:
            b = math.atan2(t.centroid[1], t.centroid[0])
            vx, vy = np.clip(t.velocity / self.mover_speed_ref, -1.0, 1.0)
            out += [1.0, min(d / self.mover_range, 1.0), math.sin(b), math.cos(b), float(vx), float(vy)]
        out += list(self.EMPTY_SLOT) * (self.mover_slots - len(near))
        return out

    def beam_ranges(self, reading):
        """Range per beam. With sector_min, each beam reports the CLOSEST return inside its angular
        sector (from the simulator's dense scan), exactly like the hardware pipeline's conservative
        resampling (sensors.processing.resample_scan), so thin corners between beams are not missed.
        The per-beam noise/dropout of the central ray is carried over unchanged (same RNG use, so
        recordings replay exactly). Hardware readings are already sector-minimised and pass through."""
        r = np.asarray(reading.ranges, dtype=np.float64)
        dense = getattr(reading, "safety_ranges", None)
        k = getattr(reading, "sector_subrays", None)
        if not self.sector_min or dense is None or not k or len(dense) != self.num_beams * k:
            return r
        sub = np.asarray(dense, dtype=np.float64).reshape(self.num_beams, k)
        centre = sub[:, sub.shape[1] // 2]                 # the central sub-ray IS the clean policy ray
        noise = np.where(np.isfinite(r) & (r < self.max_range), r - centre, 0.0)
        out = np.clip(sub.min(axis=1) + noise, 0.0, self.max_range)
        out[~np.isfinite(r)] = np.nan                      # dropout stays dropout
        return out

    def build(self, reading, pose, goal, last_cmd):
        if len(reading.ranges) != self.num_beams:
            raise ValueError(f"expected {self.num_beams} beams, got {len(reading.ranges)}")
        ranges = fill_invalid(self.beam_ranges(reading), self.max_range) / self.max_range
        dx, dy = goal[0] - pose.x, goal[1] - pose.y
        dist = math.hypot(dx, dy)
        bearing = wrap_angle(math.atan2(dy, dx) - pose.theta)
        extra = [
            min(dist / self.max_goal_dist, 1.0),
            math.sin(bearing),
            math.cos(bearing),
            last_cmd.v / self.max_linear,
            last_cmd.w / self.max_angular,
        ]
        if self.mover_slots:
            extra += self.mover_features(reading, last_cmd)
        return np.concatenate([ranges, extra]).astype(np.float32)


def observation_builder_from_config(cfg):
    max_v = max(abs(a[0]) for a in cfg.actions.values()) or 1.0
    max_w = max(abs(a[1]) for a in cfg.actions.values()) or 1.0
    return ObservationBuilder(
        num_beams=cfg.sensor.num_beams,
        max_range=cfg.sensor.max_range,
        max_goal_dist=math.hypot(cfg.world.width, cfg.world.height),
        max_linear=max_v,
        max_angular=max_w,
        sector_min=bool(cfg.sensor.get("sector_min", False)),
        mover_slots=int(cfg.sensor.get("mover_slots", 0) or 0),
        control_dt=cfg.robot.control_dt,
        mover_range=float(cfg.sensor.get("mover_range", 2.0)),
        mover_confirm=int(cfg.sensor.get("mover_confirm", 3)),
    )
