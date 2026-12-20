"""Hardware bridge: the same navigation stack, driven through a RobotBackend.

Backends:
  ros2      - physical robot via HardwareBackend (needs a sourced ROS 2 install)
  loopback  - SimulationBackend behind the SAME bridge, for testing the bridge
              without hardware. Always labelled as simulated; never reported
              as a physical connection.
  wifi      - the low-cost ESP32 robot over its own Wi-Fi network (backends/wifi_backend.py)
  virtual_wifi - a virtual ESP32 robot inside this app that speaks the same Wi-Fi protocol and drives
              the simulator (rehearse the real-robot workflow before the parts arrive). Simulated.
  usb_lidar - a real YDLIDAR plugged into this laptop, no robot (sensor only). Nothing can move,
              so "deploy" is a PREVIEW: the policy + safety layer run on the real scan and
              the page shows what they would command. No arming needed; manual drive refused.

Safety rules enforced here (server side, not just in the UI):
  * no motion unless the app is in HARDWARE mode, a backend is connected and
    an operator has explicitly ARMED the robot with a typed confirmation;
  * every command passes the SafetyLayer (limits, proximity, timeouts, e-stop);
  * manual commands are dead-man: they expire after 0.5 s;
  * link loss -> stop + disarm; e-stop -> stop + disarm (must re-arm).
A software e-stop does NOT replace a physical emergency stop.
"""
import copy
import math
import threading
import time
import traceback

import numpy as np

from backends.hardware_backend import HardwareBackend, ros2_available
from backends.simulation_backend import SimulationBackend
from backends.usb_lidar_backend import UsbLidarBackend
from navigation.bumper import BumpReaction
from navigation.route_guide import RouteGuide, route_state
from navigation.actions import STOP, DiscreteActionSpace, VelocityCommand
from navigation.core import NavigationCore
from navigation.policies import DQNPolicy, RecoveryWrapper
from safety.modes import apply_mode, public_modes, tracked_movers
from safety.safety_layer import SafetyLayer
from sensors.observation import observation_builder_from_config
from sensors.types import beam_angles

ARM_PHRASE = "ARM"
PREVIEW_GOAL = (2.0, 0.0)     # usb_lidar preview: a goal 2 m straight ahead of the sensor's front
MANUAL_TIMEOUT = 0.5


class HardwareError(ValueError):
    pass


class _PacedOutside:
    """Wraps a hardware backend so wait() for a full control period is a no-op: the bridge loop
    paces the control rate itself, outside its lock, so status reads never block. A shorter wait
    is a shield sub-step (safety.substeps > 1) inside one period and really sleeps, so the extra
    checks are spread over the period instead of running back to back; the loop's own sleep
    then covers only the rest of the period."""

    def __init__(self, inner, control_dt=None):
        self.inner = inner
        self.control_dt = control_dt

    def __getattr__(self, item):
        return getattr(self.inner, item)

    def wait(self, dt):
        if self.control_dt and dt < self.control_dt - 1e-9:
            time.sleep(dt)


class HardwareBridge:
    def __init__(self, cfg, profile, models, events, app_state):
        self.cfg = copy.deepcopy(cfg)            # own copy: the safety mode below must not leak into the app config
        self.profile = profile
        self.models = models
        self.events = events
        self.app_state = app_state                  # holds operating_mode
        self.lock = threading.RLock()
        self.backend = None
        self.drive = None
        self.kind = None
        self.status = "disconnected"                # disconnected | connected | error
        self.last_error = None
        self.armed = False
        self.mode = "idle"                          # idle | manual | autonomous
        # Shield settings (safety/modes.py). "basic" = the static-obstacle shield the robot has always
        # used; the moving-obstacle modes are opt-in here until tested on the real robot.
        self.shield_mode = "basic"
        apply_mode(cfg.safety, self.shield_mode)
        self.safety = SafetyLayer(cfg.safety, cfg.robot.radius)
        self.manual_cmd, self.manual_time = STOP, 0.0
        self.last_decision = None
        self.goal = None
        self.core = None
        self.policy = None
        self.deploy_outcome = None
        self.trail = []
        self.virtual_bot = None                     # VirtualWifiRobot for kind == "virtual_wifi"
        self.route_on, self.bumper_on = True, False  # options of the current / next autonomous run
        self.bumps = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="hardware-bridge", daemon=True)

    def start_thread(self):
        self._thread.start()

    def shutdown(self):
        self._stop.set()
        with self.lock:
            self._safe_stop()
        self._thread.join(timeout=2)

    # ------------------------------------------------------------ connection
    def _connect_wifi(self, robot_ip=None, virtual=False):
        from backends.wifi_backend import WifiBackend
        from config import Config
        profile = copy.deepcopy(self.profile)
        if virtual:
            from backends.wifi_sim_robot import VirtualWifiRobot
            self.virtual_bot = VirtualWifiRobot(self.cfg, map_seed=self.cfg.evaluation.heldout_seed_offset + 4243, port=0).start()
            profile.wifi = Config.wrap({"robot_ip": "127.0.0.1", "port": self.virtual_bot.addr[1], "local_port": 0})
            robot_ip = "127.0.0.1"
        backend = WifiBackend(profile, self.cfg.sensor, robot_ip=robot_ip)
        try:
            backend.connect(timeout=3.0)
            deadline = time.time() + 3.0              # wait for the first telemetry (scan + odometry)
            while time.time() < deadline and not backend.is_connected():
                time.sleep(0.05)
            if not backend.is_connected():
                backend.disconnect()
                raise HardwareError("The robot answered but sends no telemetry (LiDAR / odometry)")
        except Exception as e:
            self._stop_virtual()
            hint = "" if virtual else (" Join the robot's Wi-Fi network (default 'pathbot') and check it is powered; "
                                       "see docs/BUILD_GUIDE.md.")
            self.status, self.last_error = "error", f"{e}.{hint}"
            self.events.emit("error", "hardware", f"Wi-Fi robot: {e}")
            raise HardwareError(self.last_error)
        return backend

    def _stop_virtual(self):
        if self.virtual_bot is not None:
            try:
                self.virtual_bot.stop()
            except Exception:
                pass
            self.virtual_bot = None

    def connect(self, kind, port=None, robot_ip=None):
        with self.lock:
            if self.status == "connected":
                raise HardwareError("Already connected - disconnect first")
            if self.backend is not None:            # left over from a lost link (e.g. LiDAR unplugged): release it
                try:
                    self.backend.disconnect()
                except Exception:
                    pass
                self.backend, self.drive = None, None
            if kind == "ros2":
                if not ros2_available():
                    self.status, self.last_error = "disconnected", "ROS 2 (rclpy) is not installed on this machine"
                    raise HardwareError(self.last_error + ". Source a ROS 2 environment and restart the server.")
                backend = HardwareBackend(self.profile, self.cfg.sensor)
                try:
                    backend.connect()
                    deadline = time.time() + 3.0
                    while time.time() < deadline and (backend.get_pose() is None or backend.read_sensors() is None):
                        time.sleep(0.05)
                    if backend.get_pose() is None or backend.read_sensors() is None:
                        raise HardwareError("No /odom or /scan data received within 3 s - is the robot driver running?")
                except Exception as e:
                    try:
                        backend.disconnect()
                    except Exception:
                        pass
                    self.status, self.last_error = "error", str(e)
                    self.events.emit("error", "hardware", f"Connection failed: {e}")
                    raise HardwareError(str(e))
            elif kind in ("wifi", "virtual_wifi"):
                backend = self._connect_wifi(robot_ip, virtual=kind == "virtual_wifi")
            elif kind == "loopback":
                backend = SimulationBackend(self.cfg)
                backend.new_episode(map_seed=self.cfg.evaluation.heldout_seed_offset + 4242)
            elif kind == "usb_lidar":
                backend = UsbLidarBackend(self.profile, self.cfg.sensor, port=port)
                try:
                    backend.connect()
                except Exception as e:
                    self.status, self.last_error = "error", str(e)
                    self.events.emit("error", "hardware", f"USB LiDAR: {e}")
                    raise HardwareError(str(e))
            else:
                raise HardwareError("backend must be 'ros2', 'wifi', 'virtual_wifi', 'loopback' or 'usb_lidar'")
            self.backend, self.kind, self.status, self.last_error = backend, kind, "connected", None
            self.drive = backend if kind == "loopback" else _PacedOutside(backend, self.cfg.robot.control_dt)   # sim wait() integrates physics
            self.armed, self.mode, self.trail = False, "idle", []
            self.safety = SafetyLayer(self.cfg.safety, self.cfg.robot.radius)
        label = {"ros2": "ROS 2 robot", "loopback": "simulation loopback (no hardware)",
                 "wifi": f"Wi-Fi robot at {getattr(backend, 'addr', ('?',))[0]}", "virtual_wifi": "virtual Wi-Fi robot (simulated, same protocol as the ESP32)",
                 "usb_lidar": f"USB LiDAR on {getattr(backend, 'port', '?')} (sensor only, no motors)"}[kind]
        self.events.emit("info" if kind in ("loopback", "virtual_wifi") else "success", "hardware", f"Connected: {label}")

    def disconnect(self):
        with self.lock:
            if self.backend is None:
                raise HardwareError("Not connected")
            self._safe_stop()
            try:
                self.backend.disconnect()
            finally:
                self._stop_virtual()
                self.backend, self.drive, self.kind, self.status = None, None, None, "disconnected"
                self.armed, self.mode = False, "idle"
        self.events.emit("info", "hardware", "Disconnected")

    # ------------------------------------------------------------ operator actions
    def _require_motion_allowed(self):
        if self.app_state["operating_mode"] != "hardware":
            raise HardwareError("Switch the application to Hardware mode first")
        if self.status != "connected":
            raise HardwareError("No robot backend connected")

    def arm(self, confirmation):
        with self.lock:
            if self.kind == "usb_lidar":
                raise HardwareError("USB LiDAR only - there are no motors to arm. Use Preview policy instead.")
            self._require_motion_allowed()
            if confirmation != ARM_PHRASE:
                raise HardwareError(f"Type {ARM_PHRASE} to confirm that the area is clear and an operator "
                                    "is at the physical emergency stop")
            if self.safety.estop.engaged:
                raise HardwareError("Release the emergency stop before arming")
            self.armed = True
        self.events.emit("warning", "hardware", f"Robot ARMED ({self.kind}) - motion commands enabled")

    def disarm(self, reason="operator"):
        with self.lock:
            self.armed = False
            self.mode = "idle"
            self._safe_stop()
        self.events.emit("info", "hardware", f"Robot disarmed ({reason})")

    def set_estop(self, engaged):
        with self.lock:
            if engaged:
                self.safety.estop.trigger("operator")
                self.armed, self.mode = False, "idle"
                self._safe_stop()
            else:
                self.safety.estop.reset()
        self.events.emit("error" if engaged else "info", "hardware",
                         "SOFTWARE EMERGENCY STOP engaged" if engaged else "Emergency stop released (robot stays disarmed)")

    def manual(self, v, w):
        with self.lock:
            if self.kind == "usb_lidar":
                raise HardwareError("USB LiDAR only - there are no motors to drive")
            self._require_motion_allowed()
            if not self.armed:
                raise HardwareError("Arm the robot first")
            if not (math.isfinite(v) and math.isfinite(w)):
                raise HardwareError("invalid command")
            if self.mode == "autonomous":
                self.mode = "manual"            # manual override always wins
                self.events.emit("warning", "hardware", "Manual override: autonomous navigation interrupted")
            self.mode = "manual"
            self.manual_cmd = VelocityCommand(float(v), float(w))
            self.manual_time = time.time()

    def deploy(self, goal=None, route=None, bumper=None):
        """route: route guide (long way round narrow gaps). bumper: robot has a front bumper switch -
        creep into tight spots, back off + turn after a touch. Only for robots that report a bumper."""
        with self.lock:
            if route is not None:
                self.route_on = bool(route)
            if bumper is not None:
                if bumper and self.kind not in ("wifi", "virtual_wifi", "loopback"):
                    raise HardwareError("The bumper reaction needs a robot with a bumper switch (Wi-Fi robot or simulation)")
                self.bumper_on = bool(bumper)
            if self.kind == "usb_lidar":            # preview: nothing can move, so no mode / arm gate
                if self.status != "connected":
                    raise HardwareError("USB LiDAR not connected")
                goal = goal or PREVIEW_GOAL
            else:
                self._require_motion_allowed()
                if not self.armed:
                    raise HardwareError("Arm the robot first")
            entry = self.models.get("dqn")
            if not entry:
                raise HardwareError("No DQN model loaded")
            agent, train_cfg = entry[0], entry[1]
            if goal is None:
                if self.kind == "loopback":
                    goal = self.backend.world.goal
                elif self.kind == "virtual_wifi":
                    goal = self.virtual_bot.sim.world.goal
                else:
                    raise HardwareError("A goal (x, y) in the odometry frame is required")
            acts = DiscreteActionSpace.from_config(train_cfg)
            if self.kind == "usb_lidar":
                # preview: the sensor never moves, so the stuck detector would always fire; show the policy's own choice
                self.policy = DQNPolicy(agent)
            else:
                self.policy = RecoveryWrapper(DQNPolicy(agent), acts,
                                              beam_angles(train_cfg.sensor.num_beams, train_cfg.sensor.fov_deg),
                                              train_cfg.sensor.max_range, escape="open_space")
            self.policy.reset()
            bumper_on = self.bumper_on and self.kind != "usb_lidar"
            self.cfg.safety["bumper_creep_speed"] = self.cfg.bumper.creep_speed if bumper_on else 0.0
            estop = self.safety.estop
            self.safety = SafetyLayer(self.cfg.safety, self.cfg.robot.radius)
            self.safety.estop = estop
            if self.kind == "loopback":
                self.backend.bumper = bumper_on
            self.core = NavigationCore(self.drive, observation_builder_from_config(train_cfg), acts,
                                       train_cfg.robot.control_dt, train_cfg.world.goal_radius, self.safety)
            self.core.route = RouteGuide(train_cfg.robot.radius) if self.route_on else None
            self.core.bumper = BumpReaction(self.cfg.bumper, train_cfg.robot.control_dt) if bumper_on else None
            self.bumps = []
            self.core.begin(tuple(goal))
            self.goal, self.mode, self.deploy_outcome, self.trail = tuple(goal), "autonomous", None, []
        if self.kind == "usb_lidar":
            self.events.emit("info", "hardware", f"Policy preview on the real scan, goal ({goal[0]:.2f}, {goal[1]:.2f}) - no motors")
        else:
            self.events.emit("warning", "hardware", f"Autonomous navigation started to goal ({goal[0]:.2f}, {goal[1]:.2f})")

    def set_shield_mode(self, mode):
        with self.lock:
            if self.mode == "autonomous":
                raise HardwareError("Stop autonomous navigation before changing the safety mode")
            apply_mode(self.cfg.safety, mode)
            estop = self.safety.estop
            self.safety = SafetyLayer(self.cfg.safety, self.cfg.robot.radius)
            self.safety.estop = estop                    # an engaged e-stop stays engaged
            self.shield_mode = mode
        self.events.emit("info", "hardware", f"Safety mode: {mode}")

    def stop_motion(self):
        with self.lock:
            self.mode = "idle"
            self._safe_stop()
        self.events.emit("info", "hardware", "Motion stopped by operator")

    def _safe_stop(self):
        if self.backend is not None:
            try:
                self.backend.stop()
            except Exception:
                pass

    # ------------------------------------------------------------ control loop
    def _loop(self):
        dt = self.cfg.robot.control_dt
        while not self._stop.is_set():
            t0 = time.time()
            try:
                with self.lock:
                    self._tick(dt)
            except Exception as e:
                traceback.print_exc()
                with self.lock:
                    self.armed, self.mode = False, "idle"
                    self._safe_stop()
                self.events.emit("error", "hardware", f"Control loop error, robot stopped: {e}")
            time.sleep(max(0.0, dt - (time.time() - t0)))      # fixed control rate, outside the lock

    def _tick(self, dt):
        b = self.drive if self.backend is not None else None
        if b is None:
            return
        if not b.is_connected():
            if self.armed or self.mode != "idle":
                self.events.emit("error", "hardware", "Communication lost - robot stopped and disarmed")
            self.armed, self.mode, self.status = False, "idle", "error"
            self.last_error = getattr(self.backend, "error", None) or "communication lost"
            self._safe_stop()
            return
        if self.mode == "autonomous" and (self.armed or self.kind == "usb_lidar") and self.core is not None:   # usb_lidar: preview, no motors
            obs = self.core._observe(self.core.last_reading, self.core.last_pose)
            action = self.policy.act(obs, self.core.last_pose, self.goal) if obs is not None \
                else self.core.actions.index_of("stop")
            res = self.core.step(action)
            self.last_decision = res.safety
            if res.bumped:
                self.bumps.append([round(res.bumped["x"], 3), round(res.bumped["y"], 3)])
                self.events.emit("info", "hardware", "Bumper pressed - backing off and turning away")
            if res.pose:
                self.trail.append([round(res.pose.x, 3), round(res.pose.y, 3)])
            if res.reached or res.collided:
                self.deploy_outcome = "success" if res.reached else "collision"
                self.mode = "idle"
                self._safe_stop()
                self.events.emit("success" if res.reached else "error", "hardware",
                                 "Goal reached" if res.reached else "Collision during autonomous run - stopped")
            return
        cmd = STOP
        if self.armed and self.mode == "manual" and time.time() - self.manual_time < MANUAL_TIMEOUT:
            cmd = self.manual_cmd
        self.safety.override.release()
        d = self.safety.filter(cmd, b.read_sensors(), b.now(), b.is_connected(), dt)
        b.send_command(d.command)
        b.wait(dt)
        self.last_decision = d
        p = b.get_pose()
        if p and (self.mode != "idle" or not self.trail):
            self.trail.append([round(p.x, 3), round(p.y, 3)])
        self.trail = self.trail[-1500:]

    # ------------------------------------------------------------ snapshot
    def snapshot(self):
        with self.lock:
            b = self.backend
            tel = None
            world = None
            if b is not None:
                pose, reading, now = b.get_pose(), b.read_sensors(), b.now()
                d = self.last_decision
                tel = {
                    "pose": None if pose is None else {"x": pose.x, "y": pose.y, "theta": pose.theta,
                                                       "age": now - pose.timestamp},
                    "sensor": None if reading is None else {
                        "valid_fraction": reading.valid_fraction, "age": now - reading.timestamp,
                        "min_range": float(np.nanmin(reading.ranges)) if reading.valid_mask.any() else None,
                        "ranges": [None if not np.isfinite(r) else round(float(r), 3) for r in reading.ranges],
                        "angles": [round(float(a), 4) for a in reading.angles], "max_range": reading.max_range},
                    "requested": None if d is None else {"v": d.requested.v, "w": d.requested.w},
                    "executed": None if d is None else {"v": d.command.v, "w": d.command.w},
                    "safety": [] if d is None else d.reasons,
                }
                if self.kind == "usb_lidar":            # every raw point, for the LiDAR view: [deg CCW from front, mm]
                    raw, scan_no = b.read_points()
                    tel["points"] = [[round((180.0 - cw) % 360.0 - 180.0, 1), int(round(m * 1000))] for cw, m in raw]
                if self.kind in ("loopback", "virtual_wifi"):
                    w = b.world if self.kind == "loopback" else self.virtual_bot.sim.world
                    world = {"width": w.width, "height": w.height, "rects": w.rects.round(3).tolist(),
                             "goal": list(w.goal), "start": list(w.start), "movers": [],
                             "mover_radius": w.mover_radius, "goal_radius": self.cfg.world.goal_radius,
                             "robot_radius": self.cfg.robot.radius}
            return {
                "status": self.status, "kind": self.kind, "simulated": self.kind in ("loopback", "virtual_wifi"),
                "wifi": (b.status() if self.kind in ("wifi", "virtual_wifi") and b is not None else None),
                "route_guide": route_state(self.core.route if self.core else None, self.route_on),
                "bumper": {"enabled": self.bumper_on, "bumps": self.bumps,
                           "reacting": bool(self.core and self.core.bumper and self.core.bumper.active)},
                "sensor_only": self.kind == "usb_lidar",
                "lidar": {"port": b.port, "scans": scan_no, "points_per_scan": b.points_per_scan,
                          "rate_hz": round(b.rate_hz, 1)}
                if self.kind == "usb_lidar" and b is not None else None,
                "ros2_available": ros2_available(), "last_error": self.last_error, "armed": self.armed,
                "estop": self.safety.estop.engaged, "mode": self.mode, "goal": self.goal,
                "deploy_outcome": self.deploy_outcome, "telemetry": tel, "world": world,
                "shield_mode": self.shield_mode, "shield_modes": public_modes(),
                "tracked_movers": tracked_movers(self.safety, b.get_pose() if b is not None and self.status == "connected" else None),
                "trail": self.trail[-800:], "arm_phrase": ARM_PHRASE,
                "limits": {"max_linear": self.cfg.safety.max_linear_speed,
                           "max_angular": self.cfg.safety.max_angular_speed,
                           "profile_max_linear": self.profile.limits.max_linear_speed,
                           "profile_max_angular": self.profile.limits.max_angular_speed,
                           "stop_distance": self.cfg.safety.stop_distance,
                           "sensor_timeout": self.cfg.safety.sensor_timeout,
                           "manual_timeout": MANUAL_TIMEOUT},
            }
