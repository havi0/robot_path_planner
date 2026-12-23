"""Collisions in 3D worlds say whether the LiDAR could have seen the obstacle."""
import pytest

from backends.simulation_backend import SimulationBackend
from config import load_config
from environment.world import World
from navigation.actions import VelocityCommand

CFG = load_config()


def drive_into(world, steps=40):
    b = SimulationBackend(CFG)
    b.new_episode(map_seed=1, world=world)
    for _ in range(steps):
        b.send_command(VelocityCommand(0.25, 0.0))
        b.wait(CFG.robot.control_dt)
        if b.collision_detected():
            break
    assert b.collision_detected()
    return b.collision_info


def one_box(box, material="solid", label="x", movers=None):
    return World(6, 3, [], (0.5, 1.5, 0.0), (5.5, 1.5), movers=movers,
                 boxes=[box], materials=[material], labels=[label])


@pytest.mark.parametrize("box,material,expected", [
    ([2, 1, 0.0, 3, 2, 0.144], "solid", "below"),     # pallet
    ([2, 1, 0.19, 3, 2, 0.21], "solid", "above"),     # trolley lower deck
    ([2, 0, 0.0, 2.02, 3, 2.4], "glass", "glass"),    # glass wall
    ([2, 0, 0.0, 2.1, 3, 2.5], "solid", "seen"),      # wall
])
def test_static_hits_classified(box, material, expected):
    assert drive_into(one_box(box, material))["blind_spot"] == expected


def test_mover_hit_is_seen():
    w = one_box([5.8, 0, 0, 5.9, 0.1, 0.1], movers=[[2.5, 1.5, 0.0, 0.0]])
    info = drive_into(w)
    assert info["kind"] == "moving_obstacle" and info["blind_spot"] == "seen"


def test_old_world_hit_is_seen():
    w = World(6, 3, [[2, 0, 2.1, 3]], (0.5, 1.5, 0.0), (5.5, 1.5))
    assert drive_into(w)["blind_spot"] == "seen"
