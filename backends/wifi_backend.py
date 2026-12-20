"""WifiBackend: the low-cost robot (ESP32 + 360 deg LiDAR + encoder motors) over Wi-Fi/UDP.

Same RobotBackend interface as the simulator and the ROS 2 backend, so the policy, the safety
layer and the calibrate / monitor / deploy commands run on it unchanged (`--backend wifi`).

Safety (layers, outermost first): physical e-stop on the motor power line; firmware watchdog
(motors stop when no command arrives within cmd_timeout_ms); this backend's keep-alive, which
stops re-sending once the control loop has not issued a new command for watchdog.command_timeout
(so a frozen laptop program still trips the firmware watchdog); profile speed limits applied here
AND again in the firmware (after calibration scaling); the SafetyLayer upstream.
"""
import math
import socket
import threading
import time

import numpy as np

from backends import wifi_protocol as P
from backends.base import RobotBackend
from navigation.actions import STOP
from sensors.processing import resample_scan
from sensors.types import Pose, SensorReading, beam_angles


BUMP_SIDE_ANGLE = math.radians(35)   # where a left-only / right-only press is assumed to touch (robot frame)


def reading_from_bins(ranges_mm, sens, target_angles, max_range, now):
    """360 counter-clockwise range bins in mm (0 = no return), as the firmware sends them,
    -> SensorReading in the training beam layout plus the dense scan for the safety layer."""
    ranges_mm = np.asarray(ranges_mm)
    n = len(ranges_mm)
    ranges = ranges_mm / 1000.0
    ranges[ranges_mm == 0] = np.inf                      # no return
    ranges[(ranges > 0) & (ranges < sens.min_valid_range)] = np.nan
    offset = math.radians(sens.scan_angle_offset_deg)
    inc = 2 * math.pi / n
    resampled = resample_scan(ranges, 0.0, inc, target_angles, max_range,
                              min_valid_range=sens.min_valid_range, angle_offset=offset)
    raw_ang = offset + inc * np.arange(n)
    ok = np.isfinite(ranges) & (ranges > sens.min_valid_range)
    return SensorReading(resampled, target_angles.copy(), max_range, now,
                         safety_ranges=np.minimum(ranges[ok], max_range),
                         safety_angles=(raw_ang[ok] + np.pi) % (2 * np.pi) - np.pi)


class WifiBackend(RobotBackend):
    name = "wifi"

    def __init__(self, profile, sensor_cfg, robot_ip=None, port=None, local_port=0):
        self.profile = profile
        w = profile.get("wifi") or {}
        self.addr = (robot_ip or w.get("robot_ip", "192.168.4.1"), int(port or w.get("port", 4210)))
        self.local_port = int(local_port or w.get("local_port", 0))
        self.target_angles = beam_angles(sensor_cfg.num_beams, sensor_cfg.fov_deg)
        self.max_range = sensor_cfg.max_range
        self._lock = threading.Lock()
        self._sock = None
        self._running = False
        self._threads = []
        self._seq = 0
        self._tel = None                  # latest Telemetry
        self._tel_time = 0.0              # laptop time it arrived
        self._scan = None
        self._pose = None
        self._scan_times = {}             # telemetry seq -> robot scan_time_us (for latency)
        self._last_cmd = STOP
        self._last_cmd_time = 0.0         # when the control loop last called send_command
        self._next_tick = None
        self.dropped = 0                  # malformed / foreign packets
        self.latencies_ms = []            # full loop: scan done -> command applied (robot clock)
        self._last_applied = None
        self.fw_version = None
        self.errors = []
        self.last_sent = STOP
        self._bump, self._bump_prev, self.bump_count = None, 0, 0     # bumper switch (FLAG_BUMP_*)

    # ---------- lifecycle ----------
    def connect(self, timeout=3.0):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.bind(("0.0.0.0", self.local_port))
        s.settimeout(0.2)
        self._sock = s
        self._running = True
        rx = threading.Thread(target=self._receive_loop, name="wifi-rx", daemon=True)
        rx.start()
        geo, lim, wd = self.profile.geometry, self.profile.limits, self.profile.watchdog
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.fw_version is None:
            self._send(P.encode_hello(self._next_seq(), int(time.monotonic() * 1e6), geo.wheel_base, geo.wheel_radius,
                                      lim.max_linear_speed, lim.max_angular_speed, int(wd.command_timeout * 1000)))
            t = time.monotonic()
            while time.monotonic() - t < 0.3 and self.fw_version is None:
                time.sleep(0.01)
        if self.fw_version is None:
            self.disconnect()
            raise ConnectionError(f"No answer from the robot at {self.addr[0]}:{self.addr[1]}. Is the laptop on the "
                                  "robot's Wi-Fi network and the robot switched on?")
        ka = threading.Thread(target=self._keepalive_loop, name="wifi-keepalive", daemon=True)
        ka.start()
        self._threads = [rx, ka]

    def disconnect(self):
        if self._sock is not None:
            try:
                self.stop()
            except OSError:
                pass
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        if self._sock is not None:
            self._sock.close()
        self._sock = None

    # ---------- networking ----------
    def _next_seq(self):
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        return self._seq

    def _send(self, data):
        if self._sock is not None:
            self._sock.sendto(data, self.addr)

    def _receive_loop(self):
        while self._running:
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                kind, seq, payload = P.decode(data)
            except P.ProtocolError:
                self.dropped += 1
                continue
            if kind == P.HELLO_ACK:
                self.fw_version = payload["fw_version"]
            elif kind == P.TELEMETRY:
                try:
                    self._on_telemetry(payload)
                except Exception as e:      # a bad packet must never kill the receiver
                    self.errors.append(f"telemetry: {e}")

    def _on_telemetry(self, t):
        now = time.monotonic()
        reading = reading_from_bins(t.ranges_mm, self.profile.sensor, self.target_angles, self.max_range, now)
        bump = t.bump
        with self._lock:
            if bump and not self._bump_prev:      # a new press (the firmware latches short ones)
                a = {P.FLAG_BUMP_LEFT: BUMP_SIDE_ANGLE, P.FLAG_BUMP_RIGHT: -BUMP_SIDE_ANGLE}.get(bump, 0.0)
                r = float(self.profile.geometry.radius)
                self._bump = {"x": t.x + r * math.cos(t.theta + a), "y": t.y + r * math.sin(t.theta + a),
                              "angle": a, "kind": "bumper", "time": now}
                self.bump_count += 1
            self._bump_prev = bump
            self._tel, self._tel_time = t, now
            self._scan = reading
            self._pose = Pose(t.x, t.y, t.theta, now)
            self._scan_times[t.seq] = t.scan_time_us
            if len(self._scan_times) > 200:
                for k in sorted(self._scan_times)[:100]:
                    del self._scan_times[k]
            st = self._scan_times.get(t.last_cmd_based_on)
            if st and t.last_cmd_applied_us > st and t.last_cmd_applied_us != self._last_applied:
                self.latencies_ms.append((t.last_cmd_applied_us - st) / 1000.0)
                self._last_applied = t.last_cmd_applied_us

    def _keepalive_loop(self):
        """Re-send the last command at 10 Hz while the control loop is alive."""
        timeout = self.profile.watchdog.command_timeout
        while self._running:
            time.sleep(0.1)
            if time.monotonic() - self._last_cmd_time < timeout:
                self._transmit(self._last_cmd)

    def _transmit(self, cmd):
        with self._lock:
            based_on = self._tel.seq if self._tel else 0
        self._send(P.encode_command(self._next_seq(), float(cmd.v), float(cmd.w), based_on))
        self.last_sent = cmd

    # ---------- RobotBackend interface ----------
    def is_connected(self):
        return self._sock is not None and self._tel is not None and \
            time.monotonic() - self._tel_time < self.profile.watchdog.odom_timeout

    def read_sensors(self):
        with self._lock:
            return self._scan

    def get_pose(self):
        with self._lock:
            return self._pose

    def send_command(self, cmd):
        lim, cal = self.profile.limits, self.profile.calibration
        v = float(np.clip(cmd.v, -lim.max_linear_speed, lim.max_linear_speed))
        w = float(np.clip(cmd.w, -lim.max_angular_speed, lim.max_angular_speed))
        v, w = v / cal.linear_scale, w / cal.angular_scale       # robot really moves scale x commanded
        out = type(cmd)(v, w)
        self._last_cmd, self._last_cmd_time = out, time.monotonic()
        self._transmit(out)

    def take_bump(self):
        """Bumper press since the last call (contact point estimated on the touched side of the front)."""
        with self._lock:
            b, self._bump = self._bump, None
        return b

    def stop(self):
        self._last_cmd, self._last_cmd_time = STOP, time.monotonic()
        for _ in range(3):                                        # repeat in case a datagram is lost
            self._transmit(STOP)

    def wait(self, dt):
        now = time.monotonic()
        self._next_tick = (self._next_tick or now) + dt
        if self._next_tick > now:
            time.sleep(self._next_tick - now)
        else:
            self._next_tick = now

    def now(self):
        return time.monotonic()

    # ---------- extras for the monitor / trial log ----------
    def status(self):
        with self._lock:
            t = self._tel
        return {"connected": self.is_connected(), "fw_version": self.fw_version, "dropped": self.dropped,
                "estop": bool(t and t.estop), "watchdog": bool(t and t.watchdog), "lidar_fault": bool(t and t.lidar_fault),
                "battery_v": (t.battery_mv / 1000.0) if t else None,
                "bumper": {"left": bool(t and t.flags & P.FLAG_BUMP_LEFT), "right": bool(t and t.flags & P.FLAG_BUMP_RIGHT),
                           "presses": self.bump_count},
                "latency_ms": self.latency_summary()}

    def latency_summary(self):
        xs = list(self.latencies_ms)
        return {"n": len(xs), "mean": float(np.mean(xs)) if xs else None, "max": float(np.max(xs)) if xs else None}
