"""The 8 real-life places: sizes, reachability, determinism, hazards, people."""
import numpy as np
import pytest

from scenarios.io import world_to_dict
from scenarios.places import PLACES, generate_place, place_reachable

NAMES = ["apartment", "house", "warehouse", "hospital_ward", "office", "restaurant", "supermarket", "classroom"]


def test_place_names():
    assert sorted(PLACES) == sorted(NAMES)
    assert PLACES["warehouse"]["size"] == (20, 14) and PLACES["apartment"]["size"] == (10, 8)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("difficulty", ["easy", "normal", "hard"])
def test_all_places_generate(name, difficulty):
    w = generate_place(name, 1, difficulty)
    assert (w.width, w.height) == PLACES[name]["size"]
    assert not w.collides(w.start[0], w.start[1], 0.15)
    assert not w.collides(w.goal[0], w.goal[1], 0.15, include_movers=False)
    assert place_reachable(w, 0.15)
    assert len(w.rooms) >= 2
    assert len(w.boxes) <= 400


def test_place_deterministic():
    a, b = generate_place("house", 5, "hard"), generate_place("house", 5, "hard")
    assert world_to_dict(a) == world_to_dict(b)
    assert world_to_dict(a) != world_to_dict(generate_place("house", 6, "hard"))


@pytest.mark.parametrize("name", NAMES)
def test_place_has_blind_spot_hazards(name):
    w = generate_place(name, 2, "normal")
    b, lh = w.boxes, w.lidar_height
    blind = [i for i in w.body_box_index if w.materials[i] == "glass" or not (b[i, 2] <= lh <= b[i, 5])]
    assert blind, f"{name}: nothing the LiDAR cannot see"


def test_hard_has_more_people():
    for name in NAMES:
        assert len(generate_place(name, 3, "hard").movers) > len(generate_place(name, 3, "easy").movers)


def test_people_follow_routes_without_walking_through_walls():
    w = generate_place("hospital_ward", 4, "hard")
    assert w.mover_routes and len(w.mover_routes) == len(w.movers)
    start = w.movers[:, :2].copy()
    walls = w.boxes[[i for i, lab in enumerate(w.labels) if lab == "wall"]][:, [0, 1, 3, 4]]
    from environment.geometry import circle_hits_rects
    for _ in range(400):
        w.step_movers(0.05)
        for m in w.movers:
            assert not circle_hits_rects(m[0], m[1], 0.05, walls)
    assert np.linalg.norm(w.movers[:, :2] - start, axis=1).max() > 1.0


def test_unknown_place_raises():
    with pytest.raises(ValueError):
        generate_place("castle", 1)


# ---------- Task 8: object task ----------
from scenarios.places import OBJECT_TARGETS, object_reached  # noqa: E402


@pytest.mark.parametrize("name", NAMES)
def test_object_goal_near_target(name):
    label = OBJECT_TARGETS[name][0]
    w = generate_place(name, 7, "normal", task="object", target_label=label)
    assert w.target["label"] == label and w.labels[w.target["box"]] == label
    assert object_reached(w, *w.goal)
    assert not w.collides(w.goal[0], w.goal[1], 0.15, include_movers=False)
    assert place_reachable(w, 0.15)


def test_object_target_roundtrip():
    from scenarios.io import world_from_dict
    w = generate_place("apartment", 7, "easy", task="object", target_label="table_top")
    assert world_from_dict(world_to_dict(w)).target == w.target


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        generate_place("apartment", 1, task="object", target_label="spaceship")


def test_place_info_roundtrip():
    from scenarios.io import world_from_dict
    w = generate_place("office", 2, "hard")
    assert world_from_dict(world_to_dict(w)).place == {"name": "office", "seed": 2, "difficulty": "hard", "task": "point"}
