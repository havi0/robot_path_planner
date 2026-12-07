"""Route guide: going the long way round a gap the robot cannot fit through."""
import math

import numpy as np

from navigation.route_guide import RouteGuide, route_state
from sensors.types import Pose, SensorReading


def _scan(pose, walls, n=360, max_range=3.0):
    """Ray-cast a dense scan against axis-aligned wall rectangles (x0, y0, x1, y1)."""
    a = np.linspace(-math.pi, math.pi, n, endpoint=False)
    r = np.full(n, max_range)
    for i, ang in enumerate(a):
        dx, dy = math.cos(pose.theta + ang), math.sin(pose.theta + ang)
        for t in np.arange(0.0, max_range, 0.01):
            x, y = pose.x + t * dx, pose.y + t * dy
            if any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in walls):
                r[i] = t
                break
    return SensorReading(ranges=r[::15], angles=a[::15], max_range=max_range, timestamp=0.0,
                         safety_ranges=r, safety_angles=a)


def _wall_with_gap(gap):
    """Vertical wall at x=2 from y=0..4 with a gap of `gap` metres centred on y=2."""
    return [(2.0, 0.0, 2.05, 2.0 - gap / 2), (2.0, 2.0 + gap / 2, 2.05, 4.0)]


def test_narrow_gap_engages_and_routes_around():
    pose, goal = Pose(1.0, 2.0, 0.0), (3.5, 2.0)
    g = RouteGuide(0.15)
    target = g.update(_scan(pose, _wall_with_gap(0.2)), pose, goal)
    assert g.engaged and g.path, "a 0.2 m gap is too narrow for a 0.30 m robot"
    # the route leaves the straight line: it goes past an end of the wall
    ys = [p[1] for p in g.path]
    assert max(abs(y - 2.0) for y in ys) > 1.0
    assert target != goal
    st = route_state(g, True)
    assert st["engaged"] and st["path"] and st["waypoint"]


def test_wide_gap_keeps_real_goal():
    pose, goal = Pose(1.0, 2.0, 0.0), (3.5, 2.0)
    g = RouteGuide(0.15)
    target = g.update(_scan(pose, _wall_with_gap(0.6)), pose, goal)
    assert not g.engaged and target == goal


def test_open_space_is_untouched():
    pose, goal = Pose(1.0, 2.0, 0.0), (3.5, 2.0)
    g = RouteGuide(0.15)
    assert g.update(_scan(pose, []), pose, goal) == goal
    assert route_state(g, True) == {"enabled": True, "engaged": False, "path": [], "waypoint": None}


def test_reset_forgets_map():
    pose, goal = Pose(1.0, 2.0, 0.0), (3.5, 2.0)
    g = RouteGuide(0.15)
    g.update(_scan(pose, _wall_with_gap(0.2)), pose, goal)
    g.reset()
    assert g.score is None and not g.engaged and not g.path


def test_blocked_shortcut_episode_succeeds():
    """End to end: the trained policy gets round a too-narrow gap only with the route guide."""
    import pytest
    from config import load_config
    from evaluation.evaluate import dqn_method, load_dqn, run_episode, with_recovery
    from scenarios.generator import generate_scenario
    import os
    if not os.path.exists("models/dqn.pt"):
        pytest.skip("no trained model")
    from safety.modes import apply_mode
    cfg = load_config()
    apply_mode(cfg.safety, "improved")
    agent, tcfg = load_dqn("models/dqn.pt")
    m = with_recovery(dqn_method(agent), tcfg, escape="open_space")
    wins = 0
    for s in range(3):
        w, _, _ = generate_scenario("blocked_shortcut", 3_200_000 + s)
        wins += run_episode(cfg, m, 0, use_safety=True, world=w, obs_cfg=tcfg, route=True).outcome == "success"
    assert wins == 3


def test_blocked_shortcut_layout_is_too_narrow_but_solvable():
    from scenarios.generator import CORE_TYPES, SCENARIO_TYPES, generate_scenario
    assert "blocked_shortcut" in SCENARIO_TYPES and "blocked_shortcut" not in CORE_TYPES
    for s in range(5):
        _, a, _ = generate_scenario("blocked_shortcut", 7_000 + s)
        assert a["route_exists"] and a["shortest_path"] > a["start_goal_distance"] + 0.3
