"""Bump reaction (robot-vacuum style).

With the bumper on, the safety layer lets the robot creep slowly into spaces its LiDAR margin would
otherwise refuse (a gap that only just fits, a corner it cannot judge). When the front bumper is
pressed the robot:

    1. backs off  back_distance at back_speed (a safety-checked reverse manoeuvre)
    2. turns away from the touched side by turn_deg (head-on: towards the side with more room)
    3. hands control back to the policy

and the touched spot is marked as an obstacle on the route guide's map, so the planner sends the
robot another way instead of into the same spot again. Repeated bumps near one spot mark it larger,
until the gap counts as closed.

    core.bumper = BumpReaction(cfg.bumper, cfg.robot.control_dt)
"""
import math

import numpy as np

from navigation.actions import VelocityCommand


class BumpReaction:
    def __init__(self, bcfg, control_dt, turn_speed=1.2):
        self.cfg, self.dt, self.turn_speed = bcfg, control_dt, turn_speed
        self.reset()

    def reset(self):
        self.plan = []               # remaining manoeuvre commands, one per control period
        self.bumps = []              # world contact points this episode
        self.count = 0

    @property
    def active(self):
        return bool(self.plan)

    def trigger(self, bump, reading):
        """Bumper pressed: queue back-off + turn-away. Returns how strongly to mark the spot (m)."""
        c = self.cfg
        self.count += 1
        near = sum(1 for (x, y) in self.bumps if math.hypot(x - bump["x"], y - bump["y"]) < 0.25)
        self.bumps.append((bump["x"], bump["y"]))
        n_back = max(1, round(float(c.get("back_distance", 0.06)) / (float(c.get("back_speed", 0.08)) * self.dt)))
        ang = bump["angle"]
        if abs(ang) < math.radians(15):          # head-on: turn to the roomier side
            side = self._roomier_side(reading)
        else:
            side = -1.0 if ang > 0 else 1.0      # touched on the left -> turn right, and vice versa
        turn = math.radians(float(c.get("turn_deg", 75))) * (1 + 0.3 * min(near, 3))   # turn further each repeat
        n_turn = max(1, round(turn / (self.turn_speed * self.dt)))
        self.plan = [VelocityCommand(-float(c.get("back_speed", 0.08)), 0.0)] * n_back + \
                    [VelocityCommand(0.0, side * self.turn_speed)] * n_turn
        return float(c.get("mark_radius", 0.05)) * (1 + min(near, 3))

    def next_command(self):
        return self.plan.pop(0)

    @staticmethod
    def _roomier_side(reading):
        if reading is None:
            return 1.0
        r = np.asarray(reading.ranges, float)
        a = np.asarray(reading.angles, float)
        ok = np.isfinite(r)
        a = (a + math.pi) % (2 * math.pi) - math.pi
        left = r[ok & (a > 0.2) & (a < 2.0)]
        right = r[ok & (a < -0.2) & (a > -2.0)]
        lm = left.mean() if left.size else 0.0
        rm = right.mean() if right.size else 0.0
        return 1.0 if lm >= rm else -1.0
