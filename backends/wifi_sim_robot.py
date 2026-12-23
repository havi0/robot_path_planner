"""Virtual Wi-Fi robot: speaks exactly the ESP32 firmware's UDP protocol, but drives the simulator.

Use it to rehearse the real-robot workflow on one laptop before the parts arrive, and in tests:

    python main.py virtual-robot                       # terminal 1 (listens on 127.0.0.1:4210)
    python main.py monitor --backend wifi --robot-ip 127.0.0.1 --drive      # terminal 2

Behaviour mirrors docs/WIFI_PROTOCOL.md and the firmware: HELLO -> HELLO_ACK; COMMANDs are clamped
to the HELLO limits; a firmware-style watchdog stops the wheels when no command arrives within
cmd_timeout_ms; TELEMETRY at 10 Hz with a 360-bin scan (mm, CCW, 0 = no return) and odometry.
"""
import math
import socket
import threading
import time

import numpy as np

from backends import wifi_protocol as P
from backends.simulation_backend import SimulationBackend
from environment.geometry import raycast
from navigation.actions import STOP, VelocityCommand


class VirtualWifiRobot:
    def __init__(self, cfg, world=None, map_seed=1, host="127.0.0.1", port=4210, bins=360, lidar_range=8.0,
                 telemetry_hz=10.0, physics_hz=50.0, bumper=True, bumper_hold=0.3):
        self.cfg = cfg
        if bumper:                           # like a firmware built with BUMPER_*_PIN wired
            import copy
            cfg = copy.deepcopy(cfg)
            cfg.bumper["enabled"] = True
        self.sim = SimulationBackend(cfg)
        self.bumper_hold = bumper_hold
        self.bump_flags, self.bump_latched, self.bump_until = 0, 0, -1e9
        self.sim.new_episode(map_seed=map_seed, world=world)
        self.addr = (host, port)
        self.bins, self.lidar_range = bins, lidar_range
        self.tel_dt, self.phys_dt = 1.0 / telemetry_hz, 1.0 / physics_hz
        self.limits = (cfg.safety.max_linear_speed, cfg.safety.max_angular_speed)
        self.cmd_timeout = 0.5
        self.client = None
        self.t0 = time.monotonic()
        self.last_cmd_rx = -1e9
        self.last_cmd = (0, 0, 0)            # (seq, based_on, applied_us)
        self.watchdog_tripped = False
        self.estop = False
        self.seq = 0
        self.received = []                   # (seq, v, w) for tests
        self._sock = None
        self._running = False
        self._threads = []
        self._lock = threading.Lock()

    def us(self):
        return int((time.monotonic() - self.t0) * 1e6)

    # ---------- lifecycle ----------
    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind(self.addr)
        self._sock.settimeout(0.05)
        self.addr = self._sock.getsockname()
        self._running = True
        self._threads = [threading.Thread(target=f, daemon=True) for f in (self._rx_loop, self._physics_loop)]
        for t in self._threads:
            t.start()
        return self

    def stop(self):
        self._running = False
        for t in self._threads:
            t.join(timeout=1.0)
        if self._sock:
            self._sock.close()

    # ---------- network ----------
    def _rx_loop(self):
        while self._running:
            try:
                data, src = self._sock.recvfrom(2048)
            except (socket.timeout, OSError):
                continue
            try:
                kind, seq, p = P.decode(data)
            except P.ProtocolError:
                continue
            self.client = src
            if kind == P.HELLO:
                self.limits = (p["max_v"], p["max_w"])
                self.cmd_timeout = p["cmd_timeout_ms"] / 1000.0
                self._sock.sendto(P.encode_hello_ack(seq, p["laptop_time_us"], self.us(), fw_version=100), src)
            elif kind == P.COMMAND:
                v = float(np.clip(p["v"], -self.limits[0], self.limits[0]))     # firmware clamps too
                w = float(np.clip(p["w"], -self.limits[1], self.limits[1]))
                with self._lock:
                    if v > 0 and time.monotonic() < self.bump_until:
                        v = 0.0                      # firmware bumper reflex: no forward while pressed
                    if not self.estop:
                        self.sim.send_command(VelocityCommand(v, w))
                    self.last_cmd_rx = time.monotonic()
                    self.watchdog_tripped = False
                    self.last_cmd = (seq, p["based_on"], self.us())
                    self.received.append((seq, v, w))

    def _physics_loop(self):
        next_tel = time.monotonic()
        while self._running:
            time.sleep(self.phys_dt)
            with self._lock:
                if time.monotonic() - self.last_cmd_rx > self.cmd_timeout and self.sim._cmd != STOP:
                    self.sim.send_command(STOP)
                    self.watchdog_tripped = True
                if self.estop:
                    self.sim.send_command(STOP)
                if not self.sim.collided:
                    self.sim.wait(self.phys_dt)
                b = self.sim.take_bump()
                if b is not None:                    # switch pressed: which side touched
                    a = b["angle"]
                    self.bump_flags = P.FLAG_BUMP if abs(a) < 0.35 else (P.FLAG_BUMP_LEFT if a > 0 else P.FLAG_BUMP_RIGHT)
                    self.bump_latched |= self.bump_flags
                    self.bump_until = time.monotonic() + self.bumper_hold
                elif time.monotonic() >= self.bump_until:
                    self.bump_flags = 0
            if time.monotonic() >= next_tel and self.client:
                next_tel += self.tel_dt
                self._send_telemetry()

    def _send_telemetry(self):
        s, w = self.sim.state, self.sim.world
        ang = s.theta + np.deg2rad(np.arange(self.bins) * 360.0 / self.bins)        # CCW from the LiDAR's 0 deg
        r = raycast(s.x, s.y, ang, getattr(w, "lidar_rects", w.rects), w.mover_circles, w.width, w.height, self.lidar_range)
        mm = np.where(r >= self.lidar_range - 1e-6, 0, np.round(r * 1000)).astype(np.uint16)
        self.seq += 1
        c = self.sim._cmd
        seq, based_on, applied = self.last_cmd
        flags = (P.FLAG_WATCHDOG if self.watchdog_tripped else 0) | (P.FLAG_ESTOP if self.estop else 0)
        with self._lock:
            flags |= self.bump_flags | self.bump_latched
            self.bump_latched = 0
        now = self.us()
        t = P.Telemetry(self.seq, now, now, s.x, s.y, s.theta, c.v, c.w, flags, 11800, seq, based_on, applied, mm)
        try:
            self._sock.sendto(P.encode_telemetry(t), self.client)
        except OSError:
            pass

    # ---------- test helpers ----------
    def press_estop(self, pressed=True):
        with self._lock:
            self.estop = pressed

    @property
    def pose(self):
        s = self.sim.state
        return s.x, s.y, s.theta


def serve(cfg, port=4210, map_seed=1, host="127.0.0.1"):
    bot = VirtualWifiRobot(cfg, map_seed=map_seed, host=host, port=port).start()
    g = bot.sim.world.goal
    print(f"Virtual Wi-Fi robot on {bot.addr[0]}:{bot.addr[1]} (map seed {map_seed}). Goal in its odometry frame: "
          f"{g[0]:.2f} {g[1]:.2f}. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        bot.stop()
