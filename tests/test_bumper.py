"""Bumper switch (navigation/bumper.py): a slow forward touch presses the bumper instead of
counting as a crash; fast hits, rear hits and moving obstacles are still collisions; after a bump
the robot backs off, turns away from the touched side and the spot is marked on the route map."""
import math
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from backends.simulation_backend import SimulationBackend  # noqa: E402
from config import load_config  # noqa: E402
from environment.world import World  # noqa: E402
from evaluation.evaluate import enable_bumper  # noqa: E402
from navigation.actions import DiscreteActionSpace, VelocityCommand  # noqa: E402
from navigation.bumper import BumpReaction  # noqa: E402
from navigation.core import NavigationCore  # noqa: E402
from navigation.route_guide import RouteGuide  # noqa: E402
from safety.safety_layer import SafetyLayer  # noqa: E402
from sensors.observation import observation_builder_from_config  # noqa: E402

CFG = enable_bumper(load_config())
R, DT = CFG.robot.radius, CFG.robot.control_dt
WALL = [[3.0, 0, 3.3, 6]]


def backend(world, cfg=CFG):
    b = SimulationBackend(cfg)
    b.new_episode(map_seed=1, world=world)
    return b


def drive(b, v, w=0.0, steps=200):
    for _ in range(steps):
        b.send_command(VelocityCommand(v, w))
        b.wait(DT)
        if b.collided or b.bump_info:
            break
    return b


def test_slow_touch_is_a_bump_not_a_crash():
    b = drive(backend(World(6, 6, WALL, (1.0, 3.0, 0.0), (5.5, 3))), 0.06)
    assert not b.collided
    bump = b.take_bump()
    assert bump and bump["kind"] == "static_obstacle" and abs(bump["angle"]) < 0.05
    assert 0 <= 3.0 - (b.state.x + R) < 2e-3                  # stopped against the wall, not inside
    assert b.take_bump() is None                              # reading it clears it


def test_fast_hit_is_still_a_collision():
    b = drive(backend(World(6, 6, WALL, (1.0, 3.0, 0.0), (5.5, 3))), 0.3)
    assert b.collided and b.bump_info is None


def test_reversing_into_a_wall_is_a_collision():
    b = drive(backend(World(6, 6, WALL, (2.0, 3.0, math.pi), (0.5, 3))), -0.06)   # back faces the wall
    assert b.collided


def test_bumper_off_keeps_original_behaviour():
    b = drive(backend(World(6, 6, WALL, (1.0, 3.0, 0.0), (5.5, 3)), load_config()), 0.06)
    assert b.collided


def test_shield_creeps_only_with_the_bumper_on():
    from sensors.types import SensorReading, beam_angles
    ang = beam_angles(24, 360)
    r = np.full(24, 3.0)
    r[int(np.abs(ang).argmin())] = R + 0.08                  # obstacle just ahead: inside the margin
    rd = SensorReading(r, ang, 3.0, 0.0)
    on = SafetyLayer(CFG.safety, R).filter(VelocityCommand(0.3, 0.0), rd, 0.0, True, DT)
    off = SafetyLayer(load_config().safety, R).filter(VelocityCommand(0.3, 0.0), rd, 0.0, True, DT)
    assert on.command.v == CFG.bumper.creep_speed and "creep" in on.reasons
    assert off.command.v == 0.0 and "proximity_stop" in off.reasons


def test_reaction_backs_off_turns_away_and_marks_the_map():
    world = World(6, 6, WALL, (2.6, 3.0, 0.3), (5.5, 3))      # heading slightly left of the wall normal
    b = backend(world)
    core = NavigationCore(b, observation_builder_from_config(CFG), DiscreteActionSpace.from_config(CFG), DT,
                          CFG.world.goal_radius, SafetyLayer(CFG.safety, R))
    core.route, core.bumper = RouteGuide(R), BumpReaction(CFG.bumper, DT)
    core.begin(world.goal)
    fwd = core.actions.index_of("forward")
    for _ in range(60):
        res = core.step(fwd)
        if res.bumped:
            break
    assert res.bumped and not res.collided
    x0, th0 = res.pose.x, res.pose.theta
    row, col = core.route._cells(np.array([[res.bumped["x"], res.bumped["y"]]]))
    assert core.route.score[row[0], col[0]] == 4             # touched spot marked as an obstacle
    steps = [core.step(fwd) for _ in range(len(core.bumper.plan))]
    assert all(s.maneuver for s in steps) and not any(s.collided for s in steps)
    assert x0 - steps[-1].pose.x > 0.03                       # backed away from the wall
    turned = (steps[-1].pose.theta - th0 + math.pi) % (2 * math.pi) - math.pi
    assert turned > math.radians(45)                         # contact was on the right -> turned left
    assert not core.bumper.active and not core.step(fwd).maneuver
