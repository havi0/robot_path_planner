"""Predictive safety shield: moving-obstacle tracking from LiDAR and predicted-conflict handling."""
import numpy as np
import pytest

from config import load_config
from environment.world import World
from navigation.actions import VelocityCommand
from safety.motion_tracker import MotionTracker, ego_transform, to_new_frame
from safety.safety_layer import SafetyLayer
from sensors.range_sensor import SimulatedRangeSensor


def scan_points(world, x, y, th):
    r = SimulatedRangeSensor(24, 360, 3.0).scan(world, x, y, th, 0.0)
    ok = np.isfinite(r.safety_ranges) & (r.safety_ranges < 2.99)
    a = r.safety_angles[ok]
    return np.column_stack([r.safety_ranges[ok] * np.cos(a), r.safety_ranges[ok] * np.sin(a)]), r


def test_ego_transform_moves_static_points_correctly():
    ego = ego_transform(0.3, 0.0, 0.25)
    assert np.allclose(to_new_frame([[1.0, 0.0]], ego), [[0.925, 0.0]])
    ego = ego_transform(0.0, 1.0, np.pi / 2)                 # turn 90 deg left in place
    assert np.allclose(to_new_frame([[1.0, 0.0]], ego), [[0.0, -1.0]], atol=1e-9)


def test_static_box_is_not_tracked_as_moving_while_robot_drives():
    w = World(6, 6, [[3.0, 2.8, 3.3, 3.1]], (1.0, 2.0, 0.0), (5, 5))
    tr = MotionTracker()
    x = 1.0
    for _ in range(12):
        pts, _ = scan_points(w, x, 2.0, 0.0)
        moving = tr.update(pts, 0.3, 0.0, 0.25)
        x += 0.3 * 0.25
    assert moving == []


def test_moving_obstacle_is_tracked_with_its_velocity():
    w = World(6, 6, [], (1.0, 3.0, 0.0), (5, 5), movers=[[2.5, 1.5, 0.0, 0.4]])
    tr = MotionTracker()
    for _ in range(6):
        pts, _ = scan_points(w, 1.0, 3.0, 0.0)
        moving = tr.update(pts, 0.0, 0.0, 0.25)
        w.step_movers(0.25)
    assert len(moving) == 1
    assert moving[0].velocity == pytest.approx([0.0, 0.4], abs=0.08)


def _shield(evasive=True):
    cfg = load_config(overrides=["safety.predictive=true", f"safety.evasive={str(evasive).lower()}"])
    return SafetyLayer(cfg.safety, cfg.robot.radius)


def _sim(shield, world, robot, cmd, steps, dt=0.25):
    """Closed loop: the robot really moves by the command the shield lets through."""
    import math
    x, y, th = robot
    reasons, min_gap = [], float("inf")
    for _ in range(steps):
        pts, reading = scan_points(world, x, y, th)
        d = shield.filter(cmd, reading, 0.0, True, dt)
        reasons += d.reasons
        v, w = d.command.v, d.command.w
        for _ in range(5):                                       # integrate robot and movers together
            h = dt / 5
            x, y, th = x + v * math.cos(th) * h, y + v * math.sin(th) * h, th + w * h
            world.step_movers(h)
            mx, my = world.movers[0][:2]
            min_gap = min(min_gap, math.hypot(mx - x, my - y) - 0.15 - world.mover_radius)
    return reasons, min_gap


CROSSINGS = [(0.45, 0.6, 1.2), (0.3, 0.9, 1.2), (0.6, 0.6, 1.2), (0.3, 0.6, 0.8)]   # (speed, ahead, side)


@pytest.mark.parametrize("speed,ahead,side", CROSSINGS)
def test_crossing_obstacle_hits_original_shield_but_not_predictive(speed, ahead, side):
    """A mover crosses the robot's path from the side. The original shield (static check only)
    reacts too late; the predictive shield yields or evades and never touches it."""
    cfg = load_config()
    mk = lambda: World(6, 6, [], (1.0, 3.0, 0.0), (5, 3), movers=[[1.0 + ahead, 3.0 + side, 0.0, -speed]])  # noqa: E731
    _, g_orig = _sim(SafetyLayer(cfg.safety, cfg.robot.radius), mk(), (1.0, 3.0, 0.0), VelocityCommand(0.3, 0.0), 24)
    reasons, g_pred = _sim(_shield(), mk(), (1.0, 3.0, 0.0), VelocityCommand(0.3, 0.0), 24)
    assert g_orig <= 0 < g_pred
    assert {"predicted_conflict", "evasive"} & set(reasons)


def test_evades_forward_when_approached_from_behind():
    w = World(8, 6, [], (2.0, 3.0, 0.0), (7, 3), movers=[[0.7, 3.0, 0.25, 0.0]])   # slower than the robot
    reasons, gap = _sim(_shield(), w, (2.0, 3.0, 0.0), VelocityCommand(0.0, 0.0), 16)
    assert "evasive" in reasons and gap > 0
    w2 = World(8, 6, [], (2.0, 3.0, 0.0), (7, 3), movers=[[0.7, 3.0, 0.25, 0.0]])
    reasons2, gap2 = _sim(_shield(evasive=False), w2, (2.0, 3.0, 0.0), VelocityCommand(0.0, 0.0), 16)
    assert "evasive" not in reasons2 and gap2 < gap              # without evasion it gets hit


def test_evasion_never_drives_into_a_static_obstacle():
    w = World(8, 6, [[2.25, 2.6, 2.6, 3.4]], (2.0, 3.0, 0.0), (7, 3), movers=[[0.7, 3.0, 0.25, 0.0]])
    shield = _shield()
    import math
    x = 2.0
    for _ in range(16):
        pts, reading = scan_points(w, x, 3.0, 0.0)
        d = shield.filter(VelocityCommand(0.0, 0.0), reading, 0.0, True, 0.25)
        x += d.command.v * 0.25
        w.step_movers(0.25)
        assert not w.collides(x, 3.0, 0.15, include_movers=False)   # never pushed into the wall ahead


def test_predictive_off_by_default_is_identical():
    cfg = load_config()
    s = SafetyLayer(cfg.safety, cfg.robot.radius)
    assert s.tracker is None and not s.predictive


# ---------------------------------------------------------------- sustained evasion, faster checks
def _sustained(**extra):
    ov = ["safety.predictive=true", "safety.evasion_mode=sustained", "safety.evasive_reverse_speed=0.25"]
    cfg = load_config(overrides=ov + [f"safety.{k}={v}" for k, v in extra.items()])
    return SafetyLayer(cfg.safety, cfg.robot.radius)


@pytest.mark.parametrize("side", [0.0, 0.15, -0.15])
def test_sustained_evasion_escapes_a_mover_walking_at_a_stopped_robot(side):
    """A mover walks straight at a robot standing side-on to it: the sustained mode drives out of
    the way. (Its advantage over the one-step mode shows in cluttered maps - see
    results/mover_study.md - not in this open room, where both escape.)"""
    w = World(6, 6, [], (3.0, 3.0, np.pi / 2), (3, 5.5), movers=[[5.2, 3.0 + side, -0.3, 0.0]])
    reasons, gap = _sim(_sustained(), w, (3.0, 3.0, np.pi / 2), VelocityCommand(0.0, 0.0), 40)
    assert "evasive" in reasons and gap > 0


def test_sustained_evasion_does_not_dither():
    """Once an escape is under way it is kept: no forward/backward flipping every period."""
    w = World(6, 6, [], (3.0, 3.0, np.pi / 2), (3, 5.5), movers=[[5.2, 3.0, -0.3, 0.0]])
    shield, x, y, th, signs = _sustained(), 3.0, 3.0, np.pi / 2, []
    import math
    for _ in range(30):
        _, reading = scan_points(w, x, y, th)
        d = shield.filter(VelocityCommand(0.0, 0.0), reading, 0.0, True, 0.25)
        if "evasive" in d.reasons and d.command.v:
            signs.append(np.sign(d.command.v))
        for _ in range(5):
            x, y, th = x + d.command.v * math.cos(th) * 0.05, y + d.command.v * math.sin(th) * 0.05, th + d.command.w * 0.05
            w.step_movers(0.05)
    flips = sum(a != b for a, b in zip(signs, signs[1:]))
    assert signs and flips <= 1


def test_repeated_scan_is_not_read_as_a_stopped_mover():
    """Shield at 8 Hz, LiDAR delivering a new scan only every other check: the mover's speed must
    still be estimated from the real scan interval, not halved by the repeats."""
    w = World(6, 6, [], (1.0, 3.0, 0.0), (5, 5), movers=[[2.5, 1.5, 0.0, 0.4]])
    shield = _sustained()
    for i in range(12):
        if i % 2 == 0:
            _, reading = scan_points(w, 1.0, 3.0, 0.0)
        shield.filter(VelocityCommand(0.0, 0.0), reading, 0.0, True, 0.125)
        w.step_movers(0.125)
    assert len(shield.moving) == 1
    assert shield.moving[0].velocity == pytest.approx([0.0, 0.4], abs=0.08)


def test_identical_scans_of_a_still_room_are_still_tracked():
    """A still robot in a still room sees identical scans; they must keep reaching the tracker
    (after one LiDAR period), or a stale 'moving' track would block the robot forever."""
    w = World(6, 6, [[3.0, 2.8, 3.3, 3.1]], (1.0, 3.0, 0.0), (5, 5))
    shield = _sustained()
    _, reading = scan_points(w, 1.0, 3.0, 0.0)
    calls = []
    orig = shield.tracker.update
    shield.tracker.update = lambda *a: calls.append(a) or orig(*a)
    for _ in range(8):
        shield.filter(VelocityCommand(0.0, 0.0), reading, 0.0, True, 0.125)
    assert 3 <= len(calls) <= 5                                   # every ~0.25 s, not every 0.125 s, not never


def test_substeps_check_the_held_command_on_fresh_scans():
    from backends.simulation_backend import SimulationBackend
    from navigation.actions import DiscreteActionSpace
    from navigation.core import NavigationCore
    from sensors.observation import observation_builder_from_config
    for n in (1, 2):
        cfg = load_config(overrides=[f"safety.substeps={n}"])
        be = SimulationBackend(cfg)
        goal = be.new_episode(map_seed=1_000_003)
        shield = SafetyLayer(cfg.safety, cfg.robot.radius)
        seen = []
        orig = shield.filter
        shield.filter = lambda req, reading, now, conn, dt: seen.append((now, dt)) or orig(req, reading, now, conn, dt)
        core = NavigationCore(be, observation_builder_from_config(cfg), DiscreteActionSpace.from_config(cfg),
                              cfg.robot.control_dt, cfg.world.goal_radius, shield)
        core.begin(goal)
        for _ in range(3):
            core.step(0)
        assert len(seen) == 3 * n and all(dt == pytest.approx(0.25 / n) for _, dt in seen)
        assert be.now() == pytest.approx(0.75)
