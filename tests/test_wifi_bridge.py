"""Low-cost Wi-Fi robot: protocol codec, WifiBackend against the virtual robot (real UDP on
localhost), watchdogs, latency measurement, calibration at a low speed limit, arena tools,
and the sector-minimum observation."""
import math
import time

import numpy as np
import pytest

from backends import wifi_protocol as P
from backends.wifi_backend import WifiBackend
from backends.wifi_sim_robot import VirtualWifiRobot
from config import Config, load_config, load_robot_profile
from environment.world import World
from navigation.actions import STOP, VelocityCommand


def profile(**over):
    p = load_robot_profile()
    p.limits.max_linear_speed, p.limits.max_angular_speed = over.get("v", 0.3), over.get("w", 1.5)
    p.calibration.linear_scale = over.get("cal", 1.0)
    p.wifi = Config.wrap({"robot_ip": "127.0.0.1", "port": 0})
    return p


def open_world():
    return World(6.0, 6.0, [[4.0, 2.5, 4.4, 3.5]], (1.0, 3.0, 0.0), (5.5, 3.0))


@pytest.fixture
def pair():
    cfg = load_config()
    bot = VirtualWifiRobot(cfg, world=open_world(), port=0).start()
    be = WifiBackend(profile(), cfg.sensor, robot_ip="127.0.0.1", port=bot.addr[1])
    be.connect(timeout=3.0)
    yield cfg, bot, be
    be.disconnect()
    bot.stop()


def wait_until(pred, timeout=3.0):
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        if pred():
            return True
        time.sleep(0.02)
    return False


# ---------------------------------------------------------------- protocol
def test_protocol_round_trips_every_message():
    k, s, p = P.decode(P.encode_hello(7, 123, 0.2, 0.0325, 0.3, 1.2, 500))
    assert (k, s) == (P.HELLO, 7) and p["wheel_base"] == pytest.approx(0.2) and p["cmd_timeout_ms"] == 500
    k, s, p = P.decode(P.encode_command(8, 0.25, -1.0, 41))
    assert (k, s, p["based_on"]) == (P.COMMAND, 8, 41) and p["w"] == pytest.approx(-1.0)
    t = P.Telemetry(9, 1000, 900, 1.5, -2.0, 0.3, 0.2, 0.1, P.FLAG_WATCHDOG, 11800, 8, 41, 950,
                    np.array([0, 500, 8000] + [1000] * 357))
    k, s, d = P.decode(P.encode_telemetry(t))
    assert k == P.TELEMETRY and d.watchdog and not d.estop and d.last_cmd_based_on == 41
    assert list(d.ranges_mm[:3]) == [0, 500, 8000] and len(d.ranges_mm) == 360


@pytest.mark.parametrize("bad", [b"", b"\x00" * 7, P.encode_command(1, 0, 0, 0)[:-3],
                                 b"\x00\x00" + P.encode_command(1, 0, 0, 0)[2:],
                                 P.encode_telemetry(P.Telemetry(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, np.zeros(360)))[:-2]])
def test_protocol_rejects_malformed_packets(bad):
    with pytest.raises(P.ProtocolError):
        P.decode(bad)


def test_protocol_rejects_other_version():
    pkt = bytearray(P.encode_command(1, 0, 0, 0))
    pkt[2] = 9
    with pytest.raises(P.ProtocolError, match="version"):
        P.decode(bytes(pkt))


# ---------------------------------------------------------------- backend <-> virtual robot
def test_connect_scan_and_pose(pair):
    cfg, bot, be = pair
    assert be.fw_version == 100 and wait_until(be.is_connected)
    r, pose = be.read_sensors(), be.get_pose()
    assert len(r.ranges) == cfg.sensor.num_beams and pose.x == pytest.approx(1.0, abs=1e-3)
    front = r.ranges[np.argmin(np.abs(r.angles))]
    assert 2.8 < front <= 3.0                           # box at x = 4.0, robot at x = 1.0: just under 3 m
    assert len(r.safety_ranges) > 300 and r.sector_subrays is None   # raw scan for the shield


def test_commands_are_clamped_and_drive_the_robot(pair):
    cfg, bot, be = pair
    be.profile.limits.max_linear_speed = 0.1
    for _ in range(8):
        be.send_command(VelocityCommand(0.3, 0.0))      # policy asks 0.3, limit is 0.1
        be.wait(0.25)
    assert max(v for _, v, _ in bot.received) == pytest.approx(0.1)
    assert 0.12 < bot.pose[0] - 1.0 < 0.3


def test_firmware_style_watchdog_stops_when_control_loop_stops(pair):
    cfg, bot, be = pair
    be.send_command(VelocityCommand(0.2, 0.0))
    assert wait_until(lambda: bot.sim._cmd.v > 0)
    # the control loop "freezes": keep-alive resends for command_timeout, then goes quiet
    assert wait_until(lambda: bot.watchdog_tripped, timeout=3.0)
    assert bot.sim._cmd == STOP
    assert wait_until(lambda: be.status()["watchdog"])


def test_estop_flag_is_reported(pair):
    cfg, bot, be = pair
    bot.press_estop()
    be.send_command(VelocityCommand(0.2, 0.0))
    assert wait_until(lambda: be.status()["estop"])
    assert bot.sim._cmd == STOP


def test_full_loop_latency_measured_on_robot_clock(pair):
    cfg, bot, be = pair
    assert wait_until(lambda: be._tel is not None)
    for _ in range(10):
        be.send_command(VelocityCommand(0.0, 0.5))
        be.wait(0.1)
    assert wait_until(lambda: be.latency_summary()["n"] >= 3)
    s = be.latency_summary()
    assert 0 < s["mean"] < 500


def test_connect_fails_clearly_without_robot():
    cfg = load_config()
    be = WifiBackend(profile(), cfg.sensor, robot_ip="127.0.0.1", port=9)   # nothing listens there
    with pytest.raises(ConnectionError, match="No answer"):
        be.connect(timeout=0.5)


def test_policy_drives_virtual_robot_end_to_end(pair):
    """The real deployment path (controller + safety layer + policy) over UDP to the virtual robot."""
    from evaluation.evaluate import load_dqn
    from navigation.actions import DiscreteActionSpace
    from navigation.controller import NavigationController
    from navigation.policies import DQNPolicy
    from safety.safety_layer import SafetyLayer
    from sensors.observation import observation_builder_from_config
    cfg, bot, be = pair
    agent, tcfg = load_dqn("models/dqn.pt")
    be.wait = lambda dt: time.sleep(dt / 4)              # 4x faster than real time is fine for the virtual robot
    ctrl = NavigationController(be, DQNPolicy(agent), observation_builder_from_config(tcfg),
                                DiscreteActionSpace.from_config(tcfg), tcfg.robot.control_dt, 0.3,
                                SafetyLayer(cfg.safety, tcfg.robot.radius))
    res = ctrl.run((2.6, 3.0), 30)
    assert res.steps > 3 and bot.pose[0] > 1.3           # it moved toward the goal under the shield


# ---------------------------------------------------------------- calibration at a low speed limit
def test_calibration_with_low_speed_limit_never_exceeds_it():
    from backends.simulation_backend import SimulationBackend
    from navigation.calibration import calibrate
    cfg = load_config()

    class Limited(SimulationBackend):
        def __init__(self, c):
            super().__init__(c)
            self.profile = profile(v=0.1, w=0.5, cal=1.0)
            self.sent = []

        def send_command(self, cmd):
            lim = self.profile.limits
            v = float(np.clip(cmd.v, -lim.max_linear_speed, lim.max_linear_speed)) / self.profile.calibration.linear_scale
            w = float(np.clip(cmd.w, -lim.max_angular_speed, lim.max_angular_speed)) / self.profile.calibration.angular_scale
            self.sent.append(v)
            super().send_command(type(cmd)(v, w))
    b = Limited(cfg)
    lin, ang = calibrate(b, cfg, distance=0.5, angle_deg=90)
    assert lin == pytest.approx(b.model.linear_scale, rel=0.08)
    assert ang == pytest.approx(b.model.angular_scale, rel=0.12)
    assert max(b.sent) <= 0.1 + 1e-9


# ---------------------------------------------------------------- arenas
def test_arena_odometry_frame_round_trip(tmp_path):
    from evaluation.arena import goal_in_odometry, load_arena, odometry_to_arena
    p = tmp_path / "a.yaml"
    p.write_text("width: 3\nheight: 3\nstart: [0.5, 0.5, 90]\ngoals:\n  - [0.5, 2.5]\n  - [2.5, 0.5]\n")
    a = load_arena(str(p))
    gx, gy = goal_in_odometry(a, 0)
    assert (gx, gy) == pytest.approx((2.0, 0.0), abs=1e-9)      # straight ahead of a robot facing +y
    assert odometry_to_arena(a, *goal_in_odometry(a, 1)) == pytest.approx((2.5, 0.5))


# ---------------------------------------------------------------- sector-minimum beams
def test_sector_min_sees_a_corner_between_beams_in_simulation_only():
    from sensors.observation import ObservationBuilder
    from sensors.range_sensor import SimulatedRangeSensor
    from sensors.types import Pose, SensorReading
    sens = SimulatedRangeSensor(24, 360, 3.0)
    w = World(6.0, 6.0, [[1.55, 1.08, 1.75, 1.12]], (1.0, 1.0, 0.0), (5.0, 5.0))   # thin box between two beams
    r = sens.scan(w, 1.0, 1.0, 0.0, 0.0)
    plain = ObservationBuilder(24, 3.0, 8.5, 0.3, 1.2, sector_min=False)
    smin = ObservationBuilder(24, 3.0, 8.5, 0.3, 1.2, sector_min=True)
    a, b = plain.beam_ranges(r), smin.beam_ranges(r)
    assert np.all(b <= a + 1e-12) and (a - b).max() > 1.0                     # sector-min catches it
    hw = SensorReading(a.copy(), r.angles, 3.0, 0.0, safety_ranges=np.ones(24 * 7), safety_angles=np.zeros(24 * 7))
    assert np.allclose(smin.beam_ranges(hw), a)                                # hardware readings pass through


# ---------------------------------------------------------------- bumper switch
def test_bump_flags_round_trip():
    t = P.Telemetry(1, 0, 0, 0, 0, 0, 0, 0, P.FLAG_BUMP_LEFT, 0, 0, 0, 0, np.zeros(360))
    d = P.decode(P.encode_telemetry(t))[2]
    assert d.bump == P.FLAG_BUMP_LEFT and not d.estop


def test_bumper_press_reaches_the_laptop_and_firmware_blocks_forward(pair):
    cfg, bot, be = pair                                   # obstacle face at x = 4.0, robot at x = 1.0 facing it
    assert wait_until(lambda: be.read_sensors() is not None)
    t0 = time.monotonic()
    bump = None
    while time.monotonic() - t0 < 60 and bump is None:    # creep at 0.08 m/s into the obstacle
        be.send_command(VelocityCommand(0.08 if bot.pose[0] > 3.3 else 0.3, 0.0))
        time.sleep(0.05)
        bump = be.take_bump()
    assert bump is not None and not bot.sim.collided
    assert abs(bump["angle"]) < 1e-6 and bump["x"] == pytest.approx(4.0, abs=0.05)   # both switches: head-on
    x = bot.pose[0]
    for _ in range(10):                                   # forward is refused by the robot itself while pressed
        be.send_command(VelocityCommand(0.08, 0.0))
        time.sleep(0.02)
    assert bot.pose[0] <= x + 1e-6 and not bot.sim.collided
    for _ in range(20):                                   # reversing away still works
        be.send_command(VelocityCommand(-0.08, 0.0))
        time.sleep(0.05)
    assert bot.pose[0] < x - 0.03
    assert be.status()["bumper"]["presses"] >= 1
