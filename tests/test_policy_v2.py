"""Policy upgrade: dueling heads, prioritized replay, n-step returns, observation memory,
actuation latency / motor lag, training-episode mixer, failure finder, ablation statistics."""
import math

import numpy as np
import pytest
import torch

from agent.dqn import DQNAgent, NStepAccumulator, PrioritizedReplayBuffer, QNetwork, SumTree
from backends.simulation_backend import SimulationBackend
from config import Config, load_config
from environment.world import World
from navigation.actions import VelocityCommand
from navigation.memory import ObservationMemory, memory_from_config, policy_input_dim
from navigation.policies import DQNPolicy, RecoveryWrapper, network_input


def cfg_with(**dqn):
    cfg = load_config()
    for k, v in dqn.items():
        cfg.dqn[k] = v
    return cfg


# ---------------------------------------------------------------- networks
def test_plain_network_keeps_original_state_dict_layout():
    keys = set(QNetwork(29, 4, (128, 128)).state_dict())
    assert keys == {"net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"}


def test_dueling_q_equals_value_plus_centred_advantage():
    net = QNetwork(10, 4, (16,), dueling=True)
    x = torch.randn(5, 10)
    z = net.trunk(x)
    a = net.adv(z)
    expected = net.value(z) + a - a.mean(1, keepdim=True)
    assert torch.allclose(net(x), expected)
    assert torch.allclose(net(x).mean(1, keepdim=True), net.value(z), atol=1e-5)   # mean_a Q = V


def test_existing_checkpoint_still_loads(tmp_path):
    from evaluation.evaluate import load_dqn
    agent, cfg = load_dqn("models/dqn.pt")
    assert agent.q.dueling is False and agent.memory_factory is None
    assert agent.obs_dim == cfg.sensor.num_beams + 5


# ---------------------------------------------------------------- prioritized replay
def test_sum_tree_total_and_proportional_find():
    t = SumTree(5)
    t.set([0, 1, 2, 3, 4], [1, 2, 3, 4, 0])
    assert t.total() == pytest.approx(10)
    assert list(t.find(np.array([0.5, 1.5, 3.5, 9.9]))) == [0, 1, 2, 3]


def test_per_samples_in_proportion_to_priority_and_weights_correct_bias():
    rng = np.random.default_rng(0)
    b = PrioritizedReplayBuffer(8, 2, rng, alpha=1.0, eps=0.0)
    for i in range(4):
        b.add(np.zeros(2), i, 0.0, np.zeros(2), False)
    b.update_priorities(np.arange(4), [1.0, 1.0, 1.0, 7.0])
    counts = np.zeros(4)
    for _ in range(400):
        *_, w, idx = b.sample_full(10, beta=1.0)
        np.add.at(counts, idx, 1)
    share = counts / counts.sum()
    assert share[3] == pytest.approx(0.7, abs=0.05)
    *_, w, idx = b.sample_full(64, beta=1.0)
    assert float(w.max()) == pytest.approx(1.0)
    assert np.all(w.numpy()[idx == 3] < w.numpy()[idx != 3].min())   # frequent samples weigh less


def test_new_transitions_get_max_priority():
    b = PrioritizedReplayBuffer(8, 1, np.random.default_rng(0), alpha=1.0, eps=0.0)
    b.add(np.zeros(1), 0, 0.0, np.zeros(1), False)
    b.update_priorities([0], [5.0])
    i = b.add(np.zeros(1), 1, 0.0, np.zeros(1), False)
    assert b.tree.tree[b.tree.n + i] == pytest.approx(5.0)


def test_agent_update_runs_with_per_dueling_and_keeps_original_sample_api():
    cfg = cfg_with(dueling=True, prioritized_replay=True, batch_size=8)
    agent = DQNAgent(6, 3, cfg.dqn, seed=0)
    for i in range(32):
        agent.buffer.add(np.random.rand(6), i % 3, 1.0, np.random.rand(6), i % 7 == 0, 0.99 ** 2)
    assert len(agent.buffer.sample(4)) == 5
    loss = agent.update()
    assert math.isfinite(loss) and agent.beta() > cfg.dqn.per_beta_start


# ---------------------------------------------------------------- n-step returns
def test_nstep_returns_with_terminal_and_truncation():
    g = 0.5
    acc = NStepAccumulator(3, g)
    out = []
    for t, r in enumerate([1.0, 2.0, 3.0, 4.0]):
        out += acc.push(f"s{t}", t, r, f"s{t + 1}", False, False)
    assert [(o[0], o[2], o[3], o[5]) for o in out] == [("s0", 1 + 0.5 * 2 + 0.25 * 3, "s3", 0.125),
                                                       ("s1", 2 + 0.5 * 3 + 0.25 * 4, "s4", 0.125)]
    out = acc.push("s4", 4, 10.0, "s5", True, False)               # terminal: flush the rest
    assert [(o[0], o[3], o[4]) for o in out] == [("s2", "s5", True), ("s3", "s5", True), ("s4", "s5", True)]
    assert out[-1][2] == 10.0 and out[-1][5] == 0.5
    acc.push("a", 0, 1.0, "b", False, False)
    out = acc.push("b", 1, 1.0, "c", False, True)                  # truncation bootstraps
    assert [o[4] for o in out] == [False, False] and out[0][5] == 0.25


# ---------------------------------------------------------------- observation memory
def _obs(dist_norm, n=3, fill=0.5):
    o = np.full(n + 5, fill, dtype=np.float32)
    o[n] = dist_norm
    return o


def test_memory_layout_current_frame_first_then_progress_then_history():
    m = ObservationMemory(base_dim=8, num_beams=3, max_goal_dist=10.0, frames=3, progress=True, stall_horizon=4)
    assert m.dim == 8 * 3 + 2
    x0 = m.push(_obs(0.5, fill=0.1))
    assert np.allclose(x0[:8], _obs(0.5, fill=0.1)) and np.allclose(x0[10:18], x0[:8]) and np.allclose(x0[18:], x0[:8])
    x1 = m.push(_obs(0.5, fill=0.2))
    assert np.allclose(x1[:8], _obs(0.5, fill=0.2)) and np.allclose(x1[10:18], _obs(0.5, fill=0.1))


def test_memory_progress_features_track_stalling_and_regress():
    m = ObservationMemory(8, 3, 10.0, frames=1, progress=True, stall_horizon=4, improve_m=0.02)
    assert list(m.push(_obs(0.5))[-2:]) == [0.0, 0.0]          # first frame sets the best distance
    for k in range(1, 6):
        x = m.push(_obs(0.55))                                   # 0.5 m further away than the best
    assert x[-2] == pytest.approx(1.0) and x[-1] == pytest.approx(0.5)
    assert m.push(_obs(0.3))[-2] == 0.0                          # improvement resets the stall counter


def test_memory_preview_does_not_change_state_and_reset_clears():
    m = ObservationMemory(8, 3, 10.0, frames=2, progress=True)
    m.push(_obs(0.5, fill=0.1))
    before = (list(m.history), m.best, m.since)
    p = m.preview(_obs(0.4, fill=0.9))
    assert (list(m.history), m.best, m.since) == before
    assert np.allclose(m.push(_obs(0.4, fill=0.9)), p)
    m.reset()
    assert m.history == [] and m.best is None


def test_default_config_memory_is_identity_and_dims():
    cfg = load_config()
    assert memory_from_config(cfg).is_identity and policy_input_dim(cfg) == cfg.sensor.num_beams + 5
    cfg.dqn.frame_stack, cfg.dqn.progress_memory = 3, True
    assert policy_input_dim(cfg) == (cfg.sensor.num_beams + 5) * 3 + 2


def test_dqn_policy_memory_is_per_episode_and_explanations_use_decision_input():
    cfg = cfg_with(frame_stack=2, progress_memory=True)
    agent = DQNAgent(policy_input_dim(cfg), 4, cfg.dqn)
    agent.memory_factory = lambda: memory_from_config(cfg)
    pol = DQNPolicy(agent)
    o1, o2 = _obs(0.5, n=24, fill=0.1), _obs(0.5, n=24, fill=0.7)
    pol.reset()
    pol.act(o1, None, None)
    pol.act(o2, None, None)
    assert np.allclose(network_input(pol, o2, decided=True), pol.last_input)
    assert np.allclose(pol.last_input[31:60], o1)                 # previous frame after the 2 progress inputs
    pol.reset()
    assert np.allclose(network_input(pol, o2)[31:60], o2)        # fresh episode: no leftover history


def test_recovery_keeps_inner_memory_in_sync():
    from navigation.actions import DiscreteActionSpace
    from sensors.types import beam_angles
    cfg = cfg_with(frame_stack=2)
    agent = DQNAgent(policy_input_dim(cfg), 4, cfg.dqn)
    agent.memory_factory = lambda: memory_from_config(cfg)
    inner = DQNPolicy(agent)
    rw = RecoveryWrapper(inner, DiscreteActionSpace.from_config(cfg), beam_angles(24, 360), 3.0, window=2, duration=3)
    rw.reset()
    from sensors.types import Pose
    for k in range(4):
        rw.act(_obs(0.5, n=24, fill=0.1 * (k + 1)), Pose(0, 0, 0), (1, 1))
    assert rw.recoveries >= 1 and np.allclose(inner.last_input[:29], _obs(0.5, n=24, fill=0.4))


# ---------------------------------------------------------------- actuation latency / motor lag
def _straight_world():
    return World(10.0, 10.0, [], (1.0, 5.0, 0.0), (9.0, 5.0))


def _drive(latency, tau, steps=1):
    cfg = load_config()
    b = SimulationBackend(cfg)
    b.new_episode(map_seed=1, world=_straight_world(), cmd_latency=latency, motor_tau=tau, motion_noise=0.0)
    b.send_command(VelocityCommand(0.3, 0.0))
    for _ in range(steps):
        b.wait(0.25)
    return b.state.x - 1.0


def test_no_latency_no_lag_is_exact_original_motion():
    assert _drive(0.0, 0.0) == pytest.approx(0.3 * 0.25)


def test_latency_delays_the_command():
    assert _drive(0.1, 0.0) == pytest.approx(0.3 * 0.15, abs=1e-6)


def test_motor_lag_approaches_commanded_speed():
    one = _drive(0.0, 0.1)
    assert 0 < one < 0.3 * 0.25
    later = _drive(0.0, 0.1, steps=8) - _drive(0.0, 0.1, steps=7)
    assert later == pytest.approx(0.3 * 0.25, rel=0.01)


def test_randomized_dynamics_drawn_after_map_so_maps_are_unchanged():
    cfg = load_config()
    a = SimulationBackend(cfg)
    a.new_episode(map_seed=42, randomize=True)
    cfg2 = load_config(overrides=["randomization.cmd_latency_s=[0.0, 0.12]", "randomization.motor_tau_s=[0.0, 0.12]"])
    b = SimulationBackend(cfg2)
    b.new_episode(map_seed=42, randomize=True)
    assert np.allclose(a.world.static_rects, b.world.static_rects)
    assert 0.0 <= b.episode_params["cmd_latency"] <= 0.12 and 0.0 <= b.episode_params["motor_tau"] <= 0.12
    assert a.episode_params["cmd_latency"] == 0.0


# ---------------------------------------------------------------- training mixer
def test_mixer_uses_training_seeds_and_fresh_worlds(tmp_path):
    from scenarios.generator import TRAIN_SEED_LIMIT
    from training.mix import EpisodeMixer
    cfg = load_config(overrides=["training.scenario_mix.p_scenario=0.7", "training.scenario_mix.per_type=2",
                                 f"training.scenario_mix.pool_path={tmp_path / 'pool.json'}"])
    mix = EpisodeMixer(cfg, seed=0)
    assert len(mix.pool) == 18 and all(s["seed"] < TRAIN_SEED_LIMIT for s in mix.pool)
    opts = [mix() for _ in range(60)]
    assert all(o["map_seed"] < TRAIN_SEED_LIMIT for o in opts)
    worlds = [o["world"] for o in opts if "world" in o]
    assert 25 < len(worlds) < 55 and len({id(w) for w in worlds}) == len(worlds)
    assert EpisodeMixer(cfg, seed=0).pool == mix.pool          # cached pool reloads identically


def test_trainer_runs_with_every_extension(tmp_path):
    from training.train_dqn import DQNTrainer
    cfg = load_config(overrides=[
        "dqn.dueling=true", "dqn.prioritized_replay=true", "dqn.n_step=3", "dqn.frame_stack=3", "dqn.progress_memory=true",
        "dqn.learning_starts=50", "dqn.batch_size=16", "training.eval_every=1000000",
        "randomization.cmd_latency_s=[0.0, 0.1]", "randomization.motor_tau_s=[0.0, 0.1]",
        "training.scenario_mix.p_scenario=0.5", "training.scenario_mix.per_type=1",
        f"training.scenario_mix.pool_path={tmp_path / 'pool.json'}"])
    t = DQNTrainer(cfg, run_dir=str(tmp_path / "run"), quiet=True)
    for _ in range(400):
        t.step()
    assert t.agent.updates > 0 and t.episode >= 1 and t.x.shape == (policy_input_dim(cfg),)
    assert sum(t.mixer.counts.values()) == t.episode + 1      # + the episode in progress
    t.save("x.pt")
    from evaluation.evaluate import load_dqn
    agent, acfg = load_dqn(str(tmp_path / "run" / "x.pt"))
    assert agent.q.dueling and agent.memory_factory is not None and agent.obs_dim == policy_input_dim(cfg)


# ---------------------------------------------------------------- stuck recovery (open-space escape)
class _Fixed:
    name = "fixed"

    def __init__(self, a):
        self.a = a

    def reset(self, **c):
        pass

    def act(self, o, p, g):
        return self.a


def _rw(escape):
    from navigation.actions import DiscreteActionSpace
    from sensors.types import beam_angles
    cfg = load_config()
    return RecoveryWrapper(_Fixed(0), DiscreteActionSpace.from_config(cfg), beam_angles(24, 360), 3.0,
                           window=3, escape=escape)


def test_open_space_escape_turns_to_most_open_beam_then_drives():
    from sensors.types import Pose
    rw = _rw("open_space")
    rw.reset()
    obs = np.full(29, 0.1, dtype=np.float32)
    obs[0] = 1.0                                    # beam 0 = -180 deg = straight behind, the only open direction
    acts = [rw.act(obs, Pose(0, 0, 0.0), (5, 0)) for _ in range(3)]
    assert rw.recoveries == 1 and rw.target is not None and abs(abs(rw.target) - math.pi) < 1e-6
    assert acts[-1] in rw.turns                      # turning toward the open side, not pushing forward
    assert rw.act(obs, Pose(0, 0, math.pi), (5, 0)) == rw.fwd      # aligned -> drive out


def test_open_space_escape_excludes_a_blocked_direction():
    from sensors.types import Pose
    rw = _rw("open_space")
    rw.reset()
    obs = np.full(29, 0.1, dtype=np.float32)
    obs[12], obs[18] = 1.0, 0.9                     # beam 12 = ahead most open, beam 18 = left (+90 deg) second
    for _ in range(3):
        rw.act(obs, Pose(0, 0, 0.0), (5, 0))
    first = rw.target
    for _ in range(3):                              # forward keeps being vetoed: pose never changes
        rw.act(obs, Pose(0, 0, 0.0), (5, 0))
    assert first == pytest.approx(0.0) and rw.target == pytest.approx(math.pi / 2, abs=1e-6)


def test_random_escape_is_the_original_behaviour_and_stays_default():
    import inspect
    assert inspect.signature(RecoveryWrapper).parameters["escape"].default == "random"
    from evaluation.recorder import build_policy
    pol, _ = build_policy("dqn_recovery", load_config(), DQNAgent(29, 4, load_config().dqn))
    assert pol.escape == "random"                   # recordings without a 'recovery' condition replay as before
