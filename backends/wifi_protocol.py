"""UDP protocol between the laptop (WifiBackend) and the ESP32 robot firmware.

Specified in docs/WIFI_PROTOCOL.md and mirrored by firmware/esp32_robot/include/protocol.h.
All integers/floats are little-endian. Every packet starts with the same 8-byte header:

    magic u16 = 0x5250 ("PR"), version u8 = 1, type u8, seq u32

  HELLO      laptop -> robot   laptop_time_us u64, wheel_base f32, wheel_radius f32, max_v f32, max_w f32,
                               cmd_timeout_ms u16
  HELLO_ACK  robot  -> laptop  echo_laptop_time_us u64, robot_time_us u64, fw_version u16
  COMMAND    laptop -> robot   v f32, w f32, based_on_telemetry_seq u32
  TELEMETRY  robot  -> laptop  robot_time_us u64, scan_time_us u64, x f32, y f32, theta f32, v f32, w f32,
                               flags u16, battery_mv u16, last_cmd_seq u32, last_cmd_based_on u32,
                               last_cmd_applied_us u64, n_bins u16, ranges u16[n_bins] (mm, 0 = no return)

Scan bins: bin i covers [i, i+1) * 360/n_bins degrees COUNTER-CLOCKWISE from the LiDAR's 0 deg mark
(the firmware converts the YDLIDAR's clockwise angles). Odometry: metres / radians, CCW positive.

Full-loop latency needs no clock synchronisation: a COMMAND carries the telemetry seq it was
computed from; the robot reports, in its own clock, when that command was applied
(last_cmd_applied_us) and which telemetry it was based on, so latency = applied - scan_time of
that telemetry, both robot times.
"""
import struct
from dataclasses import dataclass, field

import numpy as np

MAGIC, VERSION = 0x5250, 1
HELLO, HELLO_ACK, COMMAND, TELEMETRY = 1, 2, 3, 4

FLAG_ESTOP = 1 << 0          # physical e-stop pressed (motor power cut)
FLAG_WATCHDOG = 1 << 1       # firmware watchdog stopped the motors (no command in time)
FLAG_LIDAR_FAULT = 1 << 2    # no complete LiDAR revolution recently
FLAG_LOW_BATTERY = 1 << 3
FLAG_BUMP_LEFT = 1 << 4      # front bumper pressed on the left (latched until the next telemetry)
FLAG_BUMP_RIGHT = 1 << 5     # front bumper pressed on the right (single switch: LEFT only)
FLAG_BUMP = FLAG_BUMP_LEFT | FLAG_BUMP_RIGHT

_HDR = struct.Struct("<HBBI")
_HELLO = struct.Struct("<QffffH")
_ACK = struct.Struct("<QQH")
_CMD = struct.Struct("<ffI")
_TEL = struct.Struct("<QQfffffHHIIQH")
MAX_BINS = 720


class ProtocolError(ValueError):
    pass


@dataclass
class Telemetry:
    seq: int
    robot_time_us: int
    scan_time_us: int
    x: float
    y: float
    theta: float
    v: float
    w: float
    flags: int
    battery_mv: int
    last_cmd_seq: int
    last_cmd_based_on: int
    last_cmd_applied_us: int
    ranges_mm: np.ndarray = field(repr=False)

    @property
    def estop(self):
        return bool(self.flags & FLAG_ESTOP)

    @property
    def watchdog(self):
        return bool(self.flags & FLAG_WATCHDOG)

    @property
    def lidar_fault(self):
        return bool(self.flags & FLAG_LIDAR_FAULT)

    @property
    def bump(self):
        return self.flags & FLAG_BUMP


def _header(kind, seq):
    return _HDR.pack(MAGIC, VERSION, kind, seq & 0xFFFFFFFF)


def encode_hello(seq, laptop_time_us, wheel_base, wheel_radius, max_v, max_w, cmd_timeout_ms):
    return _header(HELLO, seq) + _HELLO.pack(laptop_time_us, wheel_base, wheel_radius, max_v, max_w, cmd_timeout_ms)


def encode_hello_ack(seq, echo_laptop_time_us, robot_time_us, fw_version=1):
    return _header(HELLO_ACK, seq) + _ACK.pack(echo_laptop_time_us, robot_time_us, fw_version)


def encode_command(seq, v, w, based_on):
    return _header(COMMAND, seq) + _CMD.pack(v, w, based_on & 0xFFFFFFFF)


def encode_telemetry(t: Telemetry):
    r = np.asarray(t.ranges_mm, dtype="<u2")
    if len(r) > MAX_BINS:
        raise ProtocolError("too many scan bins")
    return (_header(TELEMETRY, t.seq) + _TEL.pack(t.robot_time_us, t.scan_time_us, t.x, t.y, t.theta, t.v, t.w,
                                                  t.flags, t.battery_mv, t.last_cmd_seq, t.last_cmd_based_on,
                                                  t.last_cmd_applied_us, len(r)) + r.tobytes())


def decode(buf):
    """Returns (type, seq, payload) with payload a dict (or Telemetry). Raises ProtocolError."""
    if len(buf) < _HDR.size:
        raise ProtocolError("short packet")
    magic, ver, kind, seq = _HDR.unpack_from(buf)
    if magic != MAGIC:
        raise ProtocolError("bad magic")
    if ver != VERSION:
        raise ProtocolError(f"protocol version {ver}, expected {VERSION}")
    body = memoryview(buf)[_HDR.size:]
    try:
        if kind == HELLO:
            lt, wb, wr, mv, mw, to = _HELLO.unpack_from(body)
            return kind, seq, {"laptop_time_us": lt, "wheel_base": wb, "wheel_radius": wr, "max_v": mv, "max_w": mw,
                               "cmd_timeout_ms": to}
        if kind == HELLO_ACK:
            e, rt, fw = _ACK.unpack_from(body)
            return kind, seq, {"echo_laptop_time_us": e, "robot_time_us": rt, "fw_version": fw}
        if kind == COMMAND:
            v, w, b = _CMD.unpack_from(body)
            return kind, seq, {"v": v, "w": w, "based_on": b}
        if kind == TELEMETRY:
            f = _TEL.unpack_from(body)
            n = f[-1]
            if n > MAX_BINS or len(body) != _TEL.size + 2 * n:
                raise ProtocolError("telemetry length mismatch")
            ranges = np.frombuffer(body[_TEL.size:], dtype="<u2").astype(np.float64)
            return kind, seq, Telemetry(seq, *f[:-1], ranges_mm=ranges)
    except struct.error as e:
        raise ProtocolError(f"truncated packet: {e}") from None
    raise ProtocolError(f"unknown packet type {kind}")
