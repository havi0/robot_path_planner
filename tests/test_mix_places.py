"""Training mix with real-life places: old runs reproduce, and p_place draws 3D place worlds."""
import copy
import os

from config import load_config
from scenarios.generator import TRAIN_SEED_LIMIT
from training.mix import EpisodeMixer

# First 50 (map_seed, has world) outputs recorded with the code before places existed.
RECORDED = [(531442, True), (938624, True), (970422, False), (481356, False), (912797, False), (935786, False), (557359, True), (845302, False), (528107, True), (381389, True), (578202, True), (935493, False), (869952, False), (443229, False), (483417, True), (568817, False), (703239, False), (668975, True), (49656, True), (131882, True), (94615, False), (70209, True), (442983, False), (327756, False), (335798, True), (940846, True), (446207, True), (546880, False), (333307, True), (84089, False), (757068, True), (234604, False), (95655, True), (110560, True), (940899, True), (380721, False), (40504, True), (742022, True), (712263, False), (685030, True), (414237, False), (87230, False), (579655, True), (592459, False), (769778, False), (979418, True), (635845, False), (563626, True), (518005, True), (450307, True)]


def _cfg(tmp_path, **extra):
    cfg = copy.deepcopy(load_config())
    cfg.training["scenario_mix"] = {"p_scenario": 0.4, "per_type": 2, "pool_path": os.path.join(str(tmp_path), "pool.json"), **extra}
    return cfg


def test_mixer_unchanged_without_places(tmp_path):
    m = EpisodeMixer(_cfg(tmp_path), seed=3)
    got = []
    for _ in range(50):
        o = m()
        got.append((o["map_seed"], "world" in o))
    assert got == RECORDED


def test_mixer_draws_places(tmp_path):
    cfg = _cfg(tmp_path, places={"names": ["apartment", "classroom"], "p_place": 1.0, "difficulties": ["easy"]})
    m = EpisodeMixer(cfg, seed=3)
    assert m.active
    for _ in range(6):
        o = m()
        w = o["world"]
        assert w.has_boxes and w.place["name"] in ("apartment", "classroom")
        assert w.place["seed"] < TRAIN_SEED_LIMIT
    assert m.counts["place"] == 6


def test_place_worlds_are_fresh_copies(tmp_path):
    """Cached place worlds are handed out as copies: an episode can't change the next one's world."""
    cfg = _cfg(tmp_path, places={"names": ["apartment"], "p_place": 1.0, "difficulties": ["easy"], "seeds": 1})
    m = EpisodeMixer(cfg, seed=3)
    a, b = m()["world"], m()["world"]
    assert a.place is not None and a is not b and a.place == b.place
