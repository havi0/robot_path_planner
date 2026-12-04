"""Short-term observation memory for a reactive policy.

A memoryless policy cannot tell "I just tried this" from "this is new", so it gets stuck in
dead ends and U-shaped traps. ObservationMemory gives the network a little history, computed
ONLY from the observation stream, so it works identically in simulation and on the robot:

    network input = [ current frame (N+5) | progress features (2, optional) | previous frames ... ]

  * frames      the last `frames` observations, newest first (older slots repeat the first
                frame at the start of an episode)
  * progress    stall  = steps since the goal distance last improved by >= improve_m, / horizon (0..1)
                regress = how far the robot is behind its best goal distance so far, in metres (0..1)

The current frame stays at indices 0..N+4, so per-decision explanations (which neutralise
inputs of the current frame) keep working unchanged.
"""
import math

import numpy as np


class ObservationMemory:
    def __init__(self, base_dim, num_beams, max_goal_dist, frames=1, progress=False,
                 stall_horizon=40, improve_m=0.02):
        self.base_dim, self.num_beams = base_dim, num_beams
        self.max_goal_dist = max_goal_dist
        self.frames = max(1, int(frames))
        self.progress = bool(progress)
        self.stall_horizon, self.improve_m = stall_horizon, improve_m
        self.reset()

    @property
    def dim(self):
        return self.base_dim * self.frames + (2 if self.progress else 0)

    @property
    def is_identity(self):
        return self.frames == 1 and not self.progress

    def reset(self):
        self.history = []
        self.best = None
        self.since = 0

    def _features(self, obs, history, best, since):
        dist = float(obs[self.num_beams]) * self.max_goal_dist
        if best is None or dist < best - self.improve_m:
            best, since = dist, 0
        else:
            since += 1
        hist = ([obs] + history)[: self.frames]
        hist += [hist[-1]] * (self.frames - len(hist))
        parts = [hist[0]]
        if self.progress:
            parts.append(np.array([min(since / self.stall_horizon, 1.0), min(max(dist - best, 0.0), 1.0)],
                                  dtype=np.float32))
        parts += hist[1:]
        return np.concatenate(parts).astype(np.float32), best, since

    def push(self, obs):
        """Record `obs` as the newest observation and return the network input."""
        obs = np.asarray(obs, dtype=np.float32)
        if self.is_identity:
            return obs
        x, self.best, self.since = self._features(obs, self.history, self.best, self.since)
        self.history = ([obs] + self.history)[: self.frames - 1] if self.frames > 1 else []
        return x

    def preview(self, obs):
        """The network input for `obs` WITHOUT recording it (for explanations)."""
        obs = np.asarray(obs, dtype=np.float32)
        if self.is_identity:
            return obs
        return self._features(obs, self.history, self.best, self.since)[0]


def memory_from_config(cfg):
    """ObservationMemory described by a (training) config. Defaults reproduce the original
    memoryless 29-input policy, so older checkpoints are unaffected."""
    from sensors.observation import observation_builder_from_config
    b = observation_builder_from_config(cfg)
    d = cfg.dqn
    return ObservationMemory(b.dim, b.num_beams, math.hypot(cfg.world.width, cfg.world.height),
                             frames=d.get("frame_stack", 1), progress=d.get("progress_memory", False),
                             stall_horizon=d.get("stall_horizon", 40))


def policy_input_dim(cfg):
    return memory_from_config(cfg).dim
