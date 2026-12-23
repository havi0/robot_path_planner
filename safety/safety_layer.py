"""Safety layer: every command from the policy (or a human) passes through
SafetyLayer.filter() before reaching a backend. The policy cannot bypass it.

Checks, in priority order:
    1. emergency stop latched             -> stop
    2. communication lost                 -> stop
    3. sensor data missing / stale        -> stop
    4. too many invalid beams             -> stop
    5. manual override active             -> use operator's command instead of the policy's
    6. velocity limits                    -> clamp
    7. predicted motion unsafe            -> the footprint is swept along the arc the (v, w) command
                                             produces; if it would come within the clearance of a sensed
                                             obstacle, translation is removed (stop / turn in place)
    8. acceleration limits                -> ramp speed-ups (stopping is never delayed)
"""
import math
from dataclasses import dataclass, field

import numpy as np

from navigation.actions import STOP, VelocityCommand


@dataclass
class SafetyDecision:
    command: VelocityCommand
    requested: VelocityCommand
    reasons: list = field(default_factory=list)

    @property
    def intervened(self):
        return bool(self.reasons)

    @property
    def stopped(self):
        return self.command.v == 0 and self.command.w == 0 and \
            (self.requested.v != 0 or self.requested.w != 0)


class EmergencyStop:
    """Latching e-stop: once triggered it stays engaged until explicitly reset."""

    def __init__(self):
        self.engaged = False
        self.reason = None

    def trigger(self, reason="manual"):
        self.engaged = True
        self.reason = reason

    def reset(self):
        self.engaged = False
        self.reason = None


class ManualOverride:
    def __init__(self):
        self.active = False
        self.command = STOP

    def engage(self, cmd=STOP):
        self.active, self.command = True, cmd

    def release(self):
        self.active, self.command = False, STOP


class SafetyLayer:
    def __init__(self, scfg, robot_radius):
        self.cfg = scfg
        self.robot_radius = robot_radius
        self.estop = EmergencyStop()
        self.override = ManualOverride()
        self.last_output = STOP
        self.intervention_count = 0
        # Predictive mode (safety.predictive): track moving obstacles and check predicted conflicts.
        self.predictive = bool(scfg.get("predictive", False))
        self.tracker = None
        self.moving = []
        self.evading = None                  # escape arc under way (sustained evasion), for commitment
        self._scan_pts, self._ego_t, self._ego_vt, self._ego_wt = None, 0.0, 0.0, 0.0
        if self.predictive:
            from safety.motion_tracker import MotionTracker
            self.tracker = MotionTracker()

    def reset_motion_state(self):
        self.last_output = STOP
        if self.tracker:
            self.tracker.reset()
            self.moving = []
        self.evading = None
        self._scan_pts, self._ego_t, self._ego_vt, self._ego_wt = None, 0.0, 0.0, 0.0

    def filter(self, requested, reading, now, connected, dt, maneuver=False):
        """maneuver=True: a bump reaction (navigation/bumper.py) is driving; it may reverse."""
        reasons = []
        self._maneuver = maneuver
        if self.tracker is not None and reading is not None:
            # Ego motion since the tracker last saw a NEW scan. When the shield runs faster than the
            # LiDAR (safety.substeps on a ~7 Hz YDLIDAR X2) the same scan (identical points) can arrive
            # twice; feeding it again would read as "nothing moved" and halve mover speeds, so a repeat
            # within one LiDAR period (repeat_scan_s) is skipped and its elapsed motion carried over
            # (average v, w over the interval). Older repeats are real: a still robot in a still room
            # sees identical scans, and skipping those forever would freeze stale mover tracks.
            self._ego_t += dt
            self._ego_vt += self.last_output.v * dt
            self._ego_wt += self.last_output.w * dt
            pts = self._points(reading)
            repeat = self._scan_pts is not None and pts.shape == self._scan_pts.shape \
                and np.array_equal(pts, self._scan_pts) and self._ego_t < float(self.cfg.get("repeat_scan_s", 0.2))
            if not repeat:
                T = self._ego_t
                self.moving = self.tracker.update(pts, self._ego_vt / T, self._ego_wt / T, T)
                self._scan_pts, self._ego_t, self._ego_vt, self._ego_wt = pts, 0.0, 0.0, 0.0
        cmd = self._check(requested, reading, now, connected, dt, reasons)
        if self.tracker is not None and not (set(reasons) & {"emergency_stop", "communication_lost", "sensor_timeout",
                                                              "sensor_fault", "invalid_command"}) \
                and not any(r.startswith("emergency_stop") for r in reasons) and not self.override.active:
            cmd = self._predictive(cmd, reading, dt, reasons)
        if reasons:
            self.intervention_count += 1
        self.last_output = cmd
        return SafetyDecision(cmd, requested, reasons)

    def _check(self, requested, reading, now, connected, dt, reasons):
        c = self.cfg
        if self.estop.engaged:
            reasons.append(f"emergency_stop({self.estop.reason})")
            return STOP
        if not connected:
            reasons.append("communication_lost")
            return STOP
        if reading is None or now - reading.timestamp > c.sensor_timeout:
            reasons.append("sensor_timeout")
            return STOP
        if reading.valid_fraction < c.min_valid_beam_fraction:
            reasons.append("sensor_fault")
            return STOP

        cmd = requested
        if self.override.active:
            cmd = self.override.command
            reasons.append("manual_override")

        v, w = cmd.v, cmd.w
        if not (math.isfinite(v) and math.isfinite(w)):
            reasons.append("invalid_command")
            return STOP
        if not c.allow_reverse and v < 0 and not self.override.active and not getattr(self, "_maneuver", False):
            v = 0.0
            reasons.append("reverse_blocked")
        v_lim = float(np.clip(v, -c.max_linear_speed, c.max_linear_speed))
        w_lim = float(np.clip(w, -c.max_angular_speed, c.max_angular_speed))
        if (v_lim, w_lim) != (v, w):
            reasons.append("velocity_limited")
        v, w = v_lim, w_lim
        if v > 0 and self._person_ahead(reading):   # camera sees a person ahead: slow, like a service robot
            cap = float(c.get("person_max_speed", c.max_linear_speed))
            if v > cap:
                v = cap
                reasons.append("person_slow")

        vy = cmd.vy                       # sideways velocity: holonomic robots only (0 otherwise)
        if vy:
            if not math.isfinite(vy):
                reasons.append("invalid_command")
                return STOP
            vy_lim = float(np.clip(vy, -c.max_linear_speed, c.max_linear_speed))
            if vy_lim != vy:
                reasons.append("velocity_limited")
            vy = vy_lim
            if self.motion_blocked(reading, v, w, dt, vy=vy):
                v, vy = 0.0, 0.0          # keep only the rotation: safe for a circular footprint
                reasons.append("proximity_stop")
        elif v != 0 and self.motion_blocked(reading, v, w, dt):
            creep = float(c.get("bumper_creep_speed", 0.0) or 0.0)
            if v > 0 and creep > 0 and not getattr(self, "_maneuver", False) and not self._mover_near() \
                    and not self._person_ahead(reading, within=0.8):
                v = min(v, creep)         # bumper on: creep in slowly; a touch presses the bumper
                reasons.append("creep")
            else:
                v = 0.0                   # keep only the rotation: safe for a circular footprint
                reasons.append("proximity_stop")

        # acceleration limits on speeding up only
        last = self.last_output
        if abs(v) > abs(last.v):
            dv = c.max_linear_accel * dt
            v_r = float(np.clip(v, last.v - dv, last.v + dv))
            if v_r != v:
                reasons.append("accel_limited")
            v = v_r
        if abs(w) > abs(last.w):
            dw = c.max_angular_accel * dt
            w_r = float(np.clip(w, last.w - dw, last.w + dw))
            if w_r != w:
                reasons.append("accel_limited")
            w = w_r
        if vy and abs(vy) > abs(last.vy):
            dv = c.max_linear_accel * dt
            vy_r = float(np.clip(vy, last.vy - dv, last.vy + dv))
            if vy_r != vy:
                reasons.append("accel_limited")
            vy = vy_r
        return VelocityCommand(v, w, vy) if vy else VelocityCommand(v, w)

    def _person_ahead(self, reading, within=None, half_angle=math.radians(60)):
        """The depth camera labels a person within `within` m in front of the robot."""
        p = getattr(reading, "person_points", None)
        if p is None or not len(p):
            return False
        within = float(self.cfg.get("person_slow_range", 1.2)) if within is None else within
        d = np.hypot(p[:, 0], p[:, 1])
        ahead = (p[:, 0] > 0) & (np.abs(np.arctan2(p[:, 1], p[:, 0])) < half_angle)
        return bool(np.any(ahead & (d < within)))

    def _mover_near(self, within=0.8):
        """A tracked moving obstacle within `within` m: never creep towards people or pets."""
        for tr in self.moving or []:
            if len(tr.points) and float(np.hypot(tr.points[:, 0], tr.points[:, 1]).min()) < within:
                return True
        return False

    # ------------------------------------------------------------------ predictive mode
    @staticmethod
    def _points(reading):
        """Points for the moving-obstacle tracker: LiDAR only (camera-assist points excluded)."""
        sr = getattr(reading, "lidar_safety_ranges", None)
        sr = reading.safety_ranges if sr is None else sr
        if sr is not None:
            ok = np.isfinite(sr)
            r, a = sr[ok], reading.safety_angles[ok]
        else:
            ok = reading.valid_mask
            r, a = reading.ranges[ok], reading.angles[ok]
        return np.column_stack([r * np.cos(a), r * np.sin(a)])

    def _poses(self, v, w, times):
        """Robot centre (in the current robot frame) at the given times when driving (v, w)."""
        if abs(w) < 1e-6:
            return np.column_stack([v * times, np.zeros_like(times)])
        return np.column_stack([v / w * np.sin(w * times), v / w * (1 - np.cos(w * times))])

    def conflict_margin(self, v, w, dt, horizon=None, drive_time=None):
        """Smallest predicted clearance (m) to any tracked MOVING obstacle if the robot drives (v, w)
        for `drive_time` (default: one control period) and then stops, over `horizon` seconds
        (constant-velocity prediction). Negative = predicted contact closer than robot radius +
        mover margin. +inf if nothing moves."""
        if not self.moving:
            return float("inf")
        c = self.cfg
        H = horizon if horizon is not None else c.get("prediction_horizon", 1.2)
        ts = np.linspace(0.0, H, int(np.ceil(H / 0.05)) + 1)
        drive = np.minimum(ts, dt if drive_time is None else drive_time)   # drive, then stand still
        robot = self._poses(v, w, drive)                 # (T, 2)
        need = self.robot_radius + c.get("mover_margin", 0.10)
        worst = float("inf")
        for tr in self.moving:
            pts = tr.points[None, :, :] + ts[:, None, None] * tr.velocity[None, None, :]   # (T, P, 2)
            d = np.hypot(pts[..., 0] - robot[:, 0:1], pts[..., 1] - robot[:, 1:2]).min()
            worst = min(worst, float(d) - need)
        return worst

    def _predictive(self, cmd, reading, dt, reasons):
        """Block commands predicted to conflict with a moving obstacle; if even standing still is
        predicted to be hit, evade forward (only along a path the static check allows)."""
        if not self.moving:
            self.evading = None
            return cmd
        c = self.cfg
        if c.get("evasion_mode", "step") == "sustained" and c.get("evasive", True):
            out = self._sustained_evasion(cmd, reading, dt, reasons)
            if out is not cmd:
                return out                               # escaping a predicted hit on the stopped robot
        stay = self.conflict_margin(0.0, cmd.w, dt)
        if cmd.v != 0:
            go = self.conflict_margin(cmd.v, cmd.w, dt)
            if go >= 0:
                return cmd                               # no predicted conflict
            if stay >= 0:
                reasons.append("predicted_conflict")      # yield: let the obstacle pass
                return VelocityCommand(0.0, cmd.w)
            if go >= stay and not c.get("evasive", True):
                return cmd                               # both conflict; driving on is the lesser evil
        if stay >= 0 or not c.get("evasive", True):
            return cmd
        # Standing still is predicted to be hit: try escape motions the static check allows -
        # forward, and (only as an evasive safety action) a short, slow reverse.
        best, best_m = None, stay
        rev = float(c.get("evasive_reverse_speed", 0.15))
        speeds = [c.max_linear_speed] + ([-rev] if rev > 0 else [])
        for v in speeds:
            for w in sorted({cmd.w, 0.0, c.max_angular_speed * 0.5, -c.max_angular_speed * 0.5}, key=abs):
                if self.motion_blocked(reading, v, w, dt):
                    continue
                m = self.conflict_margin(v, w, dt)
                if m > best_m + 0.02:
                    best, best_m = VelocityCommand(v, w), m
        if best is not None:
            reasons.append("evasive")
            return best
        return cmd

    def _sustained_evasion(self, cmd, reading, dt, reasons):
        """Evasion that plans further ahead (evasion_mode: sustained). Looks evasion_horizon seconds
        ahead; if standing still is predicted to be hit, picks the escape arc with the largest
        clearance assuming the robot KEEPS driving it (re-planned every period), among arcs whose
        sustained path (evasion_check_s) is free of static obstacles. The one-step check of the
        'step' mode undervalues every escape (one period moves ~7 cm), so the robot stayed put."""
        c = self.cfg
        H = float(c.get("evasion_horizon", 2.5))
        stay = self.conflict_margin(0.0, cmd.w, dt, horizon=H, drive_time=0.0)
        if stay >= 0:
            self.evading = None
            return cmd
        rev = float(c.get("evasive_reverse_speed", 0.15))
        wmax = c.max_angular_speed
        cands = [(v, w) for v in [c.max_linear_speed] + ([-rev] if rev > 0 else [])
                 for w in (0.0, 0.25 * wmax, -0.25 * wmax, 0.5 * wmax, -0.5 * wmax)]
        prev = self.evading
        # Escape arcs must be free of static obstacles for evasion_check_s; in tight spots fall
        # back to shorter checks rather than giving up and standing in the mover's way.
        for hold in (float(c.get("evasion_check_s", 1.0)), 0.5, 0.25):
            cur = self.conflict_margin(cmd.v, cmd.w, dt, horizon=H, drive_time=H) \
                if cmd.v and not self.motion_blocked(reading, cmd.v, cmd.w, hold) else -np.inf
            best, best_m, prev_m = None, max(stay, cur), None
            for v, w in cands:
                if self.motion_blocked(reading, v, w, hold):
                    continue
                m = self.conflict_margin(v, w, dt, horizon=H, drive_time=H)
                if prev is not None and (v, w) == prev:
                    prev_m = m
                if m > best_m + 0.02:
                    best, best_m = (v, w), m
            if best is not None:
                # Commit: keep the escape already under way unless another is clearly better,
                # otherwise re-planning every period flips forward/back and the robot goes nowhere.
                if prev_m is not None and prev_m > max(stay, cur) + 0.02 and prev_m >= best_m - float(c.get("evasion_switch_margin", 0.08)):
                    best = prev
                self.evading = best
                reasons.append("evasive")
                return VelocityCommand(*best)
        self.evading = None
        return cmd

    def motion_blocked(self, reading, v, w, dt, vy=0.0):
        """Predict the motion produced by (v, w) and test it against the sensed obstacles.

        The robot is a disc of radius r. Its centre follows an arc of curvature w / v. We
        sample poses every 1 cm along the path for the distance travelled this control
        period (|v| dt), but at least `stop_distance - lateral_margin` so the stopping
        margin is kept. Motion is unsafe if any sensed obstacle point would be closer than
        r + lateral_margin to a sampled pose AND closer than it is now (moving away from a
        nearby obstacle stays allowed).

        Pure rotation (v = 0) is never blocked: a circular footprint turning in place
        occupies exactly the same disc, so it cannot newly intersect anything. A robot with
        a non-circular footprint would need the rotation swept as well.
        """
        if vy:
            return self._holonomic_blocked(reading, v, w, dt, vy)
        if v == 0:
            return False
        c = self.cfg
        if reading.safety_ranges is not None:      # dense scan: corners between policy beams are seen
            ok = np.isfinite(reading.safety_ranges)
            r, a = reading.safety_ranges[ok], reading.safety_angles[ok]
        else:
            ok = reading.valid_mask
            r, a = reading.ranges[ok], reading.angles[ok]
        if r.size == 0:
            return False
        px, py = r * np.cos(a), r * np.sin(a)
        clear = self.robot_radius + c.lateral_margin
        length = max(abs(v) * dt, c.stop_distance - c.lateral_margin)
        s = np.linspace(0.0, length, max(2, int(np.ceil(length / 0.01)) + 1))[1:] * np.sign(v)
        if abs(w) < 1e-6:
            xs, ys = s, np.zeros_like(s)
        else:
            k = w / v                              # curvature (rad per metre, sign-aware)
            xs, ys = np.sin(k * s) / k, (1 - np.cos(k * s)) / k
        d_now = np.hypot(px, py)
        d = np.hypot(px[None, :] - xs[:, None], py[None, :] - ys[:, None])      # poses x points
        return bool(np.any((d < clear) & (d < d_now[None, :] - 1e-9)))

    def _holonomic_blocked(self, reading, v, w, dt, vy):
        """Same test as motion_blocked, for a holonomic command (v, vy, w): the centre follows
        p(t) = integral of R(w t) [v, vy] dt (exact for constant body velocity), sampled every
        1 cm of travel over max(speed * dt, stop_distance - lateral_margin)."""
        c = self.cfg
        if reading.safety_ranges is not None:
            ok = np.isfinite(reading.safety_ranges)
            r, a = reading.safety_ranges[ok], reading.safety_angles[ok]
        else:
            ok = reading.valid_mask
            r, a = reading.ranges[ok], reading.angles[ok]
        if r.size == 0:
            return False
        speed = math.hypot(v, vy)
        if speed == 0:
            return False
        px, py = r * np.cos(a), r * np.sin(a)
        clear = self.robot_radius + c.lateral_margin
        length = max(speed * dt, c.stop_distance - c.lateral_margin)
        t = np.linspace(0.0, length / speed, max(2, int(np.ceil(length / 0.01)) + 1))[1:]
        if abs(w) < 1e-6:
            xs, ys = v * t, vy * t
        else:
            xs = (v * np.sin(w * t) + vy * (np.cos(w * t) - 1)) / w
            ys = (v * (1 - np.cos(w * t)) + vy * np.sin(w * t)) / w
        d_now = np.hypot(px, py)
        d = np.hypot(px[None, :] - xs[:, None], py[None, :] - ys[:, None])
        return bool(np.any((d < clear) & (d < d_now[None, :] - 1e-9)))
