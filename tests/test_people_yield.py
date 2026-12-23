"""People in 3D places yield to the robot (real people step aside or wait); distracted ones don't.
The camera labels people, so the safety shield slows down near them."""
import math

import numpy as np

from config import load_config
from environment.world import World
from safety.safety_layer import SafetyLayer
from scenarios.io import world_from_dict, world_to_dict
from scenarios.places import generate_place
from sensors.types import SensorReading
from navigation.actions import VelocityCommand


def _walker(yields):
    w = World(8, 3, [], (4.0, 1.5, 0.0), (7.5, 1.5), boxes=[[7.9, 0.0, 0, 8.0, 0.1, 1.0]],
              materials=["solid"], labels=["wall"])
    w.movers = np.array([[1.0, 1.5, 0.5, 0.0]])
    w.mover_radius = 0.25
    w.mover_routes = [[(7.0, 1.5), (1.0, 1.5)]]
    w.mover_yields = [yields]
    w.robot_xy = (4.0, 1.5)
    w.robot_radius = 0.15
    return w


def _walk(w, seconds):
    closest = 9.0
    for _ in range(int(seconds / 0.05)):
        w.step_movers(0.05)
        closest = min(closest, math.hypot(w.movers[0, 0] - 4.0, w.movers[0, 1] - 1.5))
    return closest


def test_person_waits_for_robot_in_their_way():
    w = _walker(True)
    assert _walk(w, 10) >= 0.25 + 0.15 + 0.1


def test_distracted_person_walks_into_robot():
    w = _walker(False)
    assert _walk(w, 10) < 0.25 + 0.15


def test_blocked_person_turns_back():
    """Waiting forever would deadlock with a robot that is also waiting: after a while they go back."""
    w = _walker(True)
    _walk(w, 12)
    assert w.movers[0, 0] < 3.0


def test_hard_has_distracted_people_and_flags_round_trip():
    w = generate_place("office", 5, "hard")
    assert len(w.mover_yields) == len(w.movers) and not all(w.mover_yields) and any(w.mover_yields)
    assert all(generate_place("office", 5, "normal").mover_yields)
    assert world_from_dict(world_to_dict(w)).mover_yields == w.mover_yields


def _reading(person_xy):
    ang = np.linspace(-math.pi, math.pi, 24, endpoint=False)
    sa = np.linspace(-math.pi, math.pi, 360, endpoint=False)
    r = SensorReading(np.full(24, 3.0), ang, 3.0, 0.0, safety_ranges=np.full(360, 3.0), safety_angles=sa)
    r.person_points = np.array([person_xy]) if person_xy is not None else None
    return r


def test_shield_slows_near_a_person_the_camera_sees():
    cfg = load_config()
    s = SafetyLayer(cfg.safety, cfg.robot.radius)
    fast = VelocityCommand(cfg.safety.max_linear_speed, 0.0)
    s.last_output = fast
    free = s.filter(fast, _reading(None), 0.0, True, 0.1).command
    s.last_output = fast
    near = s.filter(fast, _reading((0.9, 0.1)), 0.0, True, 0.1).command
    s.last_output = fast
    behind = s.filter(fast, _reading((-0.9, 0.0)), 0.0, True, 0.1).command
    assert free.v == fast.v and behind.v == fast.v
    assert near.v <= cfg.safety.person_max_speed + 1e-9
