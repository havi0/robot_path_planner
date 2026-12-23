"""The trained policy reaches far goals on big 3D maps (step limit scales with map size)."""
import os

import pytest

from config import load_config
from scenarios.places import place_step_limit
from scenarios.places.builder import Layout

MODEL = "models/dqn.pt"


def _hall():
    L = Layout(20, 14)
    L.room(0, 0, 20, 14, "hall")
    L.wall(10, 4, 10, 10)
    L.pallet(5, 5, load=1.0)
    return L.to_world((1, 1, 0), (19, 13))


def test_step_limit_scales_only_for_3d_worlds():
    from environment.world import World
    assert place_step_limit(World(6, 6, [], (1, 1, 0), (5, 5)), 400) == 400
    import math
    assert place_step_limit(_hall(), 400) == math.ceil(400 * math.hypot(20, 14) / math.hypot(6, 6))


@pytest.mark.skipif(not os.path.exists(MODEL), reason="no trained model")
def test_far_goal_reached():
    import copy
    from evaluation.evaluate import dqn_method, load_dqn, run_episode, with_recovery
    from safety.modes import DEFAULT_SIM, apply_mode
    cfg = copy.deepcopy(load_config())
    apply_mode(cfg.safety, DEFAULT_SIM)
    agent, tcfg = load_dqn(MODEL)
    method = with_recovery(dqn_method(agent), tcfg, escape="open_space")
    ep = run_episode(cfg, method, 0, use_safety=True, world=_hall(), obs_cfg=tcfg, route=True)
    assert ep.outcome == "success", (ep.outcome, ep.steps)


def test_run_episode_uses_place_step_limit():
    from evaluation.evaluate import Method, run_episode
    from evaluation.safety_validation import ConstantPolicy
    cfg = load_config()
    w = _hall()
    ep = run_episode(cfg, Method("stop", ConstantPolicy(3)), 0, world=w)      # action 3 = stop
    assert ep.outcome == "timeout" and ep.steps == place_step_limit(w, cfg.training.max_episode_steps)
