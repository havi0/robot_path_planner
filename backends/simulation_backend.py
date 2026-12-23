"""Backend that drives the virtual differential-drive robot."""
import math

import numpy as np

from backends.base import RobotBackend
from environment.robot import RobotState, make_motion_model
from environment.world import generate_world
from navigation.actions import STOP
from sensors.range_sensor import SimulatedRangeSensor
from sensors.types import Pose


class SimulationBackend(RobotBackend):
    name = "simulation"

    def __init__(self, cfg, seed=None):
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self.sensor = SimulatedRangeSensor(cfg.sensor.num_beams, cfg.sensor.fov_deg, cfg.sensor.max_range,
                                           cfg.sensor.noise_std, cfg.sensor.dropout_prob,
                                           cfg.sensor.get("glass_return_prob", 0.05))
        self.model = make_motion_model(cfg.robot.get("kinematics"), cfg.robot.radius, rng=self.rng,
                                       params=cfg.robot.get("kinematics_params"))
        self.sub_dt = cfg.robot.control_dt / cfg.robot.physics_substeps
        self.world = None
        self.state = None
        self.sim_time = 0.0
        self.collided = False
        self.collision_info = None
        self._cmd = STOP
        self.episode_params = {}
        # Bumper switch (robot-vacuum style): a slow forward touch on a wall or static obstacle presses
        # the front bumper and stops the robot against it instead of ending the episode as a crash.
        # Faster than bumper_max_speed, outside the front half, or a moving obstacle = collision.
        bcfg = cfg.get("bumper") or {}
        self.bumper = bool(bcfg.get("enabled", False))
        self.bumper_max_speed = float(bcfg.get("max_speed", 0.1))
        self.bumper_arc = math.radians(float(bcfg.get("arc_deg", 180)))
        self.bump_info = None
        # Camera assist (3D worlds): a depth camera's points inside the robot's height are merged
        # into the safety scan only. Off by default.
        self.camera_assist = bool(cfg.sensor.get("camera_assist", False))
        self._camera = None
        self.last_depth = None

    # ---------- episode management (simulation only) ----------
    def new_episode(self, map_seed=None, world=None, density=None, randomize=False,
                    sensor_noise=None, dropout=None, motion_noise=None, num_movers=None,
                    num_obstacles=None, cmd_latency=None, motor_tau=None):
        """Create a new map (or reuse `world`) and place the robot at the start.
        Everything random in the episode is derived from `map_seed`, so an
        episode is exactly reproducible."""
        self.rng = np.random.default_rng(map_seed)
        rcfg = self.cfg.randomization
        p = {
            "density": self.cfg.world.obstacle_density,
            "linear_scale": 1.0,
            "angular_scale": 1.0,
            "motion_noise": 0.0,
            "sensor_noise": self.cfg.sensor.noise_std,
            "dropout": self.cfg.sensor.dropout_prob,
        }
        if randomize:
            p["density"] = self.rng.uniform(*rcfg.obstacle_density)
            p["linear_scale"] = self.rng.uniform(*rcfg.linear_scale)
            p["angular_scale"] = self.rng.uniform(*rcfg.angular_scale)
            p["motion_noise"] = rcfg.motion_noise_std
            p["sensor_noise"] = self.rng.uniform(*rcfg.sensor_noise_std)
            p["dropout"] = self.rng.uniform(*rcfg.sensor_dropout_prob)
        for key, val in (("density", density), ("sensor_noise", sensor_noise),
                         ("dropout", dropout), ("motion_noise", motion_noise)):
            if val is not None:
                p[key] = val
        self.episode_params = p

        self.world = world or generate_world(self.cfg.world, self.cfg.robot.radius, self.rng,
                                             density=p["density"], num_movers=num_movers,
                                             num_obstacles=num_obstacles)
        # Actuation delay and motor lag (sim-to-real: commands travel over Wi-Fi and cheap motors
        # do not reach their speed instantly). Drawn AFTER the map so maps are unchanged; zero
        # unless configured, so older recordings replay bit-exactly.
        p["cmd_latency"], p["motor_tau"] = 0.0, 0.0
        if randomize and rcfg.get("cmd_latency_s"):
            p["cmd_latency"] = float(self.rng.uniform(*rcfg.cmd_latency_s))
        if randomize and rcfg.get("motor_tau_s"):
            p["motor_tau"] = float(self.rng.uniform(*rcfg.motor_tau_s))
        for key, val in (("cmd_latency", cmd_latency), ("motor_tau", motor_tau)):
            if val is not None:
                p[key] = float(val)
        # Extra moving obstacles (training only, drawn last so everything above is unchanged).
        p["extra_movers"] = 0
        if randomize and rcfg.get("moving_obstacles") and num_movers is None:
            from environment.world import _spawn_movers
            p["extra_movers"] = int(self.rng.integers(rcfg.moving_obstacles[0], rcfg.moving_obstacles[1] + 1))
            if p["extra_movers"]:
                extra = _spawn_movers(self.world, p["extra_movers"], tuple(rcfg.get("moving_obstacle_speed", [0.1, 0.35])),
                                      self.rng, p_targeted=max(float(rcfg.get("p_targeted_mover", 0.5)), 1e-9))
                self.world.movers = np.vstack([self.world.movers.reshape(-1, 4), extra])
        self.model = make_motion_model(self.cfg.robot.get("kinematics"), self.cfg.robot.radius, p["linear_scale"],
                                       p["angular_scale"], p["motion_noise"], self.rng, self.cfg.robot.get("kinematics_params"))
        self.sensor.noise_std = p["sensor_noise"]
        self.sensor.dropout_prob = p["dropout"]
        self.state = RobotState(*self.world.start)
        self.sim_time = 0.0
        self.collided = False
        self.collision_info = None
        self.bump_info = None
        self._cam_mem = []                    # camera memory belongs to one episode / map
        self._cmd = STOP
        self._prev_cmd = STOP
        self._applied = (0.0, 0.0, 0.0)       # (v, w, vy) the wheels are actually producing
        self._since_cmd = 0.0
        return self.world.goal

    # ---------- RobotBackend interface ----------
    def is_connected(self):
        return self.world is not None

    def read_sensors(self):
        s = self.state
        reading = self.sensor.scan(self.world, s.x, s.y, s.theta, self.sim_time, self.rng)
        if self.camera_assist and getattr(self.world, "has_boxes", False):
            from sensors.camera_assist import merge_camera_points
            if self._camera is None:
                from sensors.depth_camera import DepthCamera
                self._camera = DepthCamera(**dict(self.cfg.sensor.get("camera") or {}))
            self.last_depth = self._camera.render(self.world, s.x, s.y, s.theta)
            reading = merge_camera_points(reading, self.last_depth, Pose(s.x, s.y, s.theta, self.sim_time),
                                          body_height=self.world.body_height, extra_xy=self._camera_memory(s))
        return reading

    CAMERA_MEMORY_S = 3.0      # seconds the camera remembers obstacles it saw (it only looks forward)
    CAMERA_MEMORY_RANGE = 1.5  # m: only remembered points this close to the robot are used

    def _camera_memory(self, s):
        """Obstacle points from earlier frames (people excluded: they move), then store this frame's."""
        from sensors.camera_assist import obstacle_xy
        t = self.sim_time
        mem = [(ts, xy) for ts, xy in getattr(self, "_cam_mem", []) if t - ts <= self.CAMERA_MEMORY_S and ts < t]
        old = np.vstack([xy for _, xy in mem]) if mem else None
        if old is not None:
            old = old[np.hypot(old[:, 0] - s.x, old[:, 1] - s.y) < self.CAMERA_MEMORY_RANGE]
        new = obstacle_xy(self.last_depth, body_height=self.world.body_height, people=False)
        if len(new):
            new = new[np.hypot(new[:, 0] - s.x, new[:, 1] - s.y) < self.CAMERA_MEMORY_RANGE + 1.0]
            new = np.unique(np.round(new / 0.04) * 0.04, axis=0)     # 4 cm grid: keeps memory small
            mem.append((t, new))
        self._cam_mem = mem
        return old

    def get_pose(self):
        s = self.state
        return Pose(s.x, s.y, s.theta, self.sim_time)

    def send_command(self, cmd):
        if cmd != self._cmd:
            self._prev_cmd = self._cmd
            self._since_cmd = 0.0
        self._cmd = cmd

    def _dynamics(self):
        p = self.episode_params
        return p.get("cmd_latency", 0.0), p.get("motor_tau", 0.0)

    def _target_velocity(self):
        """Command the motors are trying to follow: the previous one until the latency has passed."""
        latency, _ = self._dynamics()
        c = self._cmd if self._since_cmd >= latency else self._prev_cmd
        return (c.v, c.w, c.vy)

    def _advance_actuators(self, h):
        latency, tau = self._dynamics()
        tgt = self._target_velocity()
        if tau <= 0:
            self._applied = tgt
        else:
            k = 1.0 - math.exp(-h / tau)
            self._applied = tuple(a + (t - a) * k for a, t in zip(self._applied, tgt))
        self._since_cmd += h
        return self._applied

    # Collision checking resolution: the footprint is tested at least every MAX_CHECK_TRANSLATION
    # metres and MAX_CHECK_ROTATION radians of motion, whatever the commanded speed, so the robot
    # can never skip over an obstacle between checks (no tunnelling).
    MAX_CHECK_TRANSLATION = 0.02
    MAX_CHECK_ROTATION = 0.1

    def substeps_for(self, dt):
        """Number of collision-checked integration steps for one command of duration dt.
        Never fewer than configured (keeps existing recordings bit-exact at nominal speeds)."""
        m = self.model
        a = getattr(self, "_applied", (0.0, 0.0, 0.0))
        v = max(math.hypot(self._cmd.v, self._cmd.vy), math.hypot(a[0], a[2]))
        w = max(abs(self._cmd.w), abs(a[1]))
        trans = v * max(m.linear_scale, 1.0) * (1 + 3 * m.noise_std) * dt
        rot = w * max(m.angular_scale, 1.0) * (1 + 3 * m.noise_std) * dt
        base = max(1, round(dt / self.sub_dt))
        return max(base, math.ceil(trans / self.MAX_CHECK_TRANSLATION), math.ceil(rot / self.MAX_CHECK_ROTATION))

    def wait(self, dt):
        r = self.cfg.robot.radius
        n = self.substeps_for(dt)
        h = dt / n
        latency, tau = self._dynamics()
        ideal = latency <= 0 and tau <= 0
        for _ in range(n):
            if self.collided:
                break
            if ideal:                 # exact original path (bit-exact replays of older recordings)
                v, w, vy = self._cmd.v, self._cmd.w, self._cmd.vy
                self._applied = (v, w, vy)
            else:
                v, w, vy = self._advance_actuators(h)
            if vy:                    # holonomic robots only
                new = self.model.integrate(self.state, v, w, h, vy)
            else:
                new = self.model.integrate(self.state, v, w, h)
            self.world.robot_xy = (self.state.x, self.state.y)
            self.world.step_movers(h)
            if self.world.collides(new.x, new.y, r):
                if self.bumper and self._try_bump(self.state, new, r, v):
                    continue          # stopped against the obstacle; the rest of the period stands still
                self._record_collision(self.state, new, r)
            else:
                self.state = new
        self.sim_time += dt

    def _contact(self, before, after, r):
        """Time of impact inside the sub-step (bisection) and the touched geometry.
        Returns (last free pose, centre at first contact, kind, contact x, contact y, moved)."""
        lo, hi = 0.0, 1.0

        def pose(f):
            th = before.theta + ((after.theta - before.theta + math.pi) % (2 * math.pi) - math.pi) * f
            return RobotState(before.x + (after.x - before.x) * f, before.y + (after.y - before.y) * f, th)

        if not self.world.collides(before.x, before.y, r):
            for _ in range(14):
                mid = (lo + hi) / 2
                p = pose(mid)
                if self.world.collides(p.x, p.y, r):
                    hi = mid
                else:
                    lo = mid
        c = pose(hi)                                    # robot centre at first contact
        w = self.world
        # actual contact point = nearest point of the touched geometry to the robot centre
        cands = []
        if c.x - r < 0 or c.y - r < 0 or c.x + r > w.width or c.y + r > w.height:
            for px, py in ((0.0, c.y), (w.width, c.y), (c.x, 0.0), (c.x, w.height)):
                cands.append((math.hypot(px - c.x, py - c.y), "boundary", px, py, -1))
        for i, (xmin, ymin, xmax, ymax) in enumerate(w.rects):
            px, py = min(max(c.x, xmin), xmax), min(max(c.y, ymin), ymax)
            cands.append((math.hypot(px - c.x, py - c.y), "static_obstacle", px, py, i))
        for mx, my, mr in w.mover_circles:
            d = math.hypot(mx - c.x, my - c.y)
            k = (d - mr) / d if d > 1e-9 else 0.0
            cands.append((max(0.0, d - mr), "moving_obstacle", c.x + (mx - c.x) * k, c.y + (my - c.y) * k, -1))
        _, kind, cx, cy, idx = min(cands) if cands else (0.0, "unknown", c.x, c.y, -1)
        moved = math.hypot(after.x - before.x, after.y - before.y) > 1e-9
        self._contact_index = idx
        return (pose(lo) if moved else before), c, kind, cx, cy, moved

    def _blind_spot(self, kind, idx):
        """Could the LiDAR have seen what the robot touched? seen | above | below | glass
        (3D worlds only; boundary, people and timed blockages are always seen)."""
        w = self.world
        if kind != "static_obstacle" or not getattr(w, "has_boxes", False) or not 0 <= idx < len(w.body_box_index):
            return "seen"
        b = int(w.body_box_index[idx])
        if w.materials[b] == "glass":
            return "glass"
        z0, z1 = w.boxes[b, 2], w.boxes[b, 5]
        return "above" if z0 > w.lidar_height else "below" if z1 < w.lidar_height else "seen"

    def _try_bump(self, before, after, r, v):
        """Bumper pressed? Only a slow forward touch of a wall / static obstacle on the front half."""
        if v <= 0 or v > self.bumper_max_speed + 1e-9:
            return False
        free, c, kind, cx, cy, moved = self._contact(before, after, r)
        if kind not in ("boundary", "static_obstacle") or not moved:
            return False
        ang = (math.atan2(cy - c.y, cx - c.x) - c.theta + math.pi) % (2 * math.pi) - math.pi
        if abs(ang) > self.bumper_arc / 2:
            return False
        self.state = free
        self._cmd = STOP
        self._applied = (0.0, 0.0, 0.0)
        self.bump_info = {"x": cx, "y": cy, "angle": ang, "kind": kind, "time": self.sim_time}
        return True

    def take_bump(self):
        b, self.bump_info = self.bump_info, None
        return b

    def _record_collision(self, before, after, r):
        """Stop the robot at the last collision-free pose on its own path (never inside an
        obstacle, never teleported) and record what it hit."""
        free, c, kind, cx, cy, moved = self._contact(before, after, r)
        self.state = free
        self.collided = True
        self._cmd = STOP
        self.collision_info = {"kind": kind, "x": cx, "y": cy, "robot_x": c.x, "robot_y": c.y,
                               "time": self.sim_time, "robot_moving": moved,
                               "blind_spot": self._blind_spot(kind, self._contact_index)}

    def now(self):
        return self.sim_time

    def collision_detected(self):
        return self.collided

    def distance_to_goal(self):
        return math.hypot(self.world.goal[0] - self.state.x, self.world.goal[1] - self.state.y)
