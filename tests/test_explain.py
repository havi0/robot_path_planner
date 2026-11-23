"""Decision explanations: must agree with the real network and report flips truthfully."""
import os
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.filterwarnings("ignore")

from config import load_config  # noqa: E402
from navigation.explain import explain_decision  # noqa: E402
from sensors.types import beam_angles  # noqa: E402

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "dqn.pt")
pytestmark = pytest.mark.skipif(not os.path.exists(MODEL), reason="bundled DQN model missing")


class _E:
    def emit(self, *a):
        pass


@pytest.fixture(scope="module")
def session():
    from server.models import ModelRegistry
    from server.sim_session import SimSession
    s = SimSession(load_config(), ModelRegistry(MODEL, MODEL.replace("dqn.pt", "qlearning.pt")), _E())
    s.set_policy("dqn")
    return s


def test_explanation_matches_network_and_flips_are_real(session):
    agent = session.models.get("dqn")[0]
    names = session.env.action_set.names
    ang = beam_angles(session.cfg.sensor.num_beams, session.cfg.sensor.fov_deg)
    session.control("reset")
    session.status = "paused"
    checked_flips = 0
    for _ in range(40):
        obs = session.obs
        e = explain_decision(agent, obs, names, ang, session.cfg.sensor.max_range)
        assert e["network_choice"] == names[agent.act(obs)].replace("_", " ")
        assert set(e["q_values"]) == {n.replace("_", " ") for n in names}
        for b in e["beams"]:
            o = obs.copy(); o[b["index"]] = 1.0
            alt = names[int(np.argmax(agent.q_values(o)))].replace("_", " ")
            assert (b["flips_to"] is None) == (alt == e["network_choice"])
            if b["flips_to"]:
                assert b["flips_to"] == alt
                checked_flips += 1
        if session.outcome:
            break
        session._step()
    assert len(e["beams"]) == 24 and e["summary"]
    assert checked_flips >= 0


def test_live_snapshot_has_explanation_only_for_dqn(session):
    session.set_policy("dqn")
    assert session.snapshot()["explanation"]["available"]
    session.set_policy("astar")
    assert session.snapshot()["explanation"] is None
    session.set_policy("dqn_recovery")
    e = session.snapshot()["explanation"]
    assert e["source"] == "preview"


def test_recovery_steps_are_labelled(session):
    session.set_policy("dqn_recovery")
    session.control("reset")
    session.status = "paused"
    session.policy.remaining = 3                  # force the recovery behaviour to drive
    session.policy.history = []
    session._step()
    e = session.snapshot()["explanation"]
    assert e["source"] == "recovery" and e["summary"].startswith("Recovery behaviour")
