"""Training-episode mixer: random maps + structured scenarios (all 9 types) + a hard pool.

The original training used only random scattered maps, so the policy never met U-traps,
dead ends, narrow passages or moving obstacles before the benchmark. The mixer draws, per
episode:
    p_hard      a scenario from the failure finder's hard pool (if one is loaded)
    p_scenario  a generated scenario of a uniformly random type
    otherwise   a random map, exactly as before

Every seed is in the TRAINING range (< scenarios.generator.TRAIN_SEED_LIMIT), so training never
touches validation (1.5M+), test maps (1M+) or the evaluation/benchmark sets (3M+).
Scenarios are stored as dicts and rebuilt per episode (moving obstacles start fresh).
"""
import json
import os
import time

import numpy as np

from scenarios.generator import CORE_TYPES, TRAIN_SEED_LIMIT, generate_scenario
from scenarios.io import world_from_dict, world_to_dict

POOL_SEED_BASE = 200_000           # training-range seeds used for the scenario pool
VALIDATION_SCENARIO_BASE = 1_700_000  # validation range: checkpoint selection only


def build_pool(per_type, seed_base, robot_radius, size=6.0):
    pool = []
    for ti, kind in enumerate(CORE_TYPES):     # the original nine: keeps the training mix reproducible
        made, s = 0, seed_base + ti * 10_000
        while made < per_type:
            try:
                world, _, _ = generate_scenario(kind, s, robot_radius, size)
                pool.append({"type": kind, "seed": s, "world": world_to_dict(world)})
                made += 1
            except RuntimeError:
                pass
            s += 1
    return pool


def load_or_build_pool(path, per_type, seed_base, robot_radius):
    if path and os.path.exists(path):
        doc = json.load(open(path, encoding="utf-8"))
        if doc.get("per_type") == per_type and doc.get("seed_base") == seed_base:
            return doc["scenarios"]
    t0 = time.perf_counter()
    pool = build_pool(per_type, seed_base, robot_radius)
    if path:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = path + ".tmp"
        json.dump({"per_type": per_type, "seed_base": seed_base, "created": time.time(),
                   "build_seconds": round(time.perf_counter() - t0, 1), "scenarios": pool}, open(tmp, "w"))
        os.replace(tmp, path)
    return pool


def load_hard_pool(path):
    doc = json.load(open(path, encoding="utf-8"))
    return [f for f in doc["failures"] if f["seed"] < TRAIN_SEED_LIMIT]


class EpisodeMixer:
    """Callable used as DQNTrainer.reset_options: returns the reset options for the next episode."""

    def __init__(self, cfg, seed=0, hard_pool=None):
        m = cfg.training.get("scenario_mix") or {}
        self.p_scenario = float(m.get("p_scenario", 0.0))
        self.p_hard = float(m.get("p_hard", 0.0)) if hard_pool else 0.0
        self.rng = np.random.default_rng(seed + 7919)
        self.pool = load_or_build_pool(m.get("pool_path", "data/training_pools/mix-v1.json"),
                                       int(m.get("per_type", 60)), POOL_SEED_BASE, cfg.robot.radius) \
            if self.p_scenario > 0 else []
        self.hard = hard_pool or []
        self.counts = {"random": 0, "scenario": 0, "hard": 0}

    @property
    def active(self):
        return bool(self.pool or self.hard)

    def __call__(self):
        u = self.rng.random()
        map_seed = int(self.rng.integers(0, TRAIN_SEED_LIMIT))
        if self.hard and u < self.p_hard:
            item = self.hard[int(self.rng.integers(len(self.hard)))]
            self.counts["hard"] += 1
        elif self.pool and u < self.p_hard + self.p_scenario:
            item = self.pool[int(self.rng.integers(len(self.pool)))]
            self.counts["scenario"] += 1
        else:
            self.counts["random"] += 1
            return {"map_seed": map_seed}
        return {"map_seed": map_seed, "world": world_from_dict(item["world"])}


def validation_scenarios(robot_radius, per_type=5):
    """Fixed validation scenarios (validation seed range) used only to pick the best checkpoint."""
    return build_pool(per_type, VALIDATION_SCENARIO_BASE, robot_radius)
