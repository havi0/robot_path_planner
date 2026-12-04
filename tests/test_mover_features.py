"""Moving-obstacle observation features and people-like training movers."""
import math

import numpy as np

from config import load_config
from environment.nav_env import NavigationEnv
from environment.world import World, _spawn_movers
from navigation.memory import policy_input_dim


def test_default_observation_unchanged():
    cfg = load_config()
    env = NavigationEnv(cfg, mode="eval")
    obs, _ = env.reset(seed=1)
    assert obs.shape == (cfg.sensor.num_beams + 5,)
    assert policy_input_dim(cfg) == cfg.sensor.num_beams + 5


def test_mover_slots_extend_observation_and_memory():
    cfg = load_config(overrides=["sensor.mover_slots=2", "dqn.frame_stack=3"])
    env = NavigationEnv(cfg, mode="eval")
    obs, _ = env.reset(seed=1)
    base = cfg.sensor.num_beams + 5 + 12
    assert obs.shape == (base,)
    assert policy_input_dim(cfg) == 3 * base
    assert list(obs[-12:]) == [0, 1, 0, 1, 0, 0] * 2        # nothing tracked at the first scan


def _approach_world():
    """Empty arena; one mover walking straight at a robot that stands still."""
    return World(6.0, 6.0, np.zeros((0, 4)), (1.0, 3.0, 0.0), (5.0, 3.0), movers=[[3.6, 3.0, -0.25, 0.0]])


def test_approaching_mover_is_reported_with_its_velocity():
    cfg = load_config(overrides=["sensor.mover_slots=2"])
    env = NavigationEnv(cfg, mode="eval")
    env.reset(options={"map_seed": 5, "world": _approach_world()})
    stop = env.action_set.index_of("stop")
    seen = None
    for _ in range(12):
        obs, *_ = env.step(stop)
        if obs[-12]:
            seen = obs[-12:-6]
    assert seen is not None, "mover within 2 m was never reported"
    present, d, sb, cb, vx, vy = seen
    assert d < 1.0 and cb > 0.9                              # in front of the robot
    assert abs(vx * 0.5 - (-0.25)) < 0.08 and abs(vy) < 0.1  # moving toward it at ~0.25 m/s


def test_static_scene_raises_no_mover():
    cfg = load_config(overrides=["sensor.mover_slots=2"])
    env = NavigationEnv(cfg, mode="eval")
    env.reset(seed=11)
    left = env.action_set.index_of("turn_left")
    flags = 0
    for _ in range(30):
        obs, _, term, trunc, _ = env.step(left)
        flags += bool(obs[-12])
        if term or trunc:
            break
    assert flags <= 2


def test_targeted_movers_head_for_the_robot_path():
    w = World(6.0, 6.0, np.zeros((0, 4)), (1.0, 1.0, 0.0), (5.0, 5.0))
    rng = np.random.default_rng(0)
    m = _spawn_movers(w, 40, (0.1, 0.35), rng, p_targeted=1.0)
    assert len(m) == 40
    speeds = np.hypot(m[:, 2], m[:, 3])
    assert speeds.min() >= 0.1 - 1e-9 and speeds.max() <= 0.35 + 1e-9
    # every heading points at some point of the segment start -> 0.85 of the way to the goal
    for x, y, vx, vy in m:
        cross = []
        for f in np.linspace(0, 0.85, 200):
            tx, ty = 1 + 4 * f, 1 + 4 * f
            cross.append(abs(math.atan2(ty - y, tx - x) - math.atan2(vy, vx)) % (2 * math.pi))
        assert min(min(c, 2 * math.pi - c) for c in cross) < 0.02


def test_training_movers_only_when_configured():
    plain = NavigationEnv(load_config(), mode="train")
    plain.reset(seed=4)
    assert len(plain.backend.world.movers) == 0
    cfg = load_config(overrides=["randomization.moving_obstacles=[3, 3]"])
    env = NavigationEnv(cfg, mode="train")
    env.reset(seed=4)
    assert len(env.backend.world.movers) == 3
    ev = NavigationEnv(cfg, mode="eval")                     # evaluation is never randomised
    ev.reset(seed=4)
    assert len(ev.backend.world.movers) == 0
