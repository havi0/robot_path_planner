"""Furniture and room builder for the real-life places."""
from scenarios.io import world_from_dict, world_to_dict
from scenarios.places.builder import Layout


def test_wall_with_door_leaves_gap():
    L = Layout(6, 4)
    L.wall(0, 2, 5, 2, doors=[(2.0, 0.9)])
    w = L.to_world((0.5, 0.5, 0), (5.5, 3.5))
    assert not w.collides(2.45, 2.0, 0.15)
    assert w.collides(1.0, 2.0, 0.15) and w.collides(3.5, 2.0, 0.15)


def test_vertical_wall_with_door():
    L = Layout(6, 6)
    L.wall(3, 0, 3, 6, doors=[(1.0, 0.9)])
    w = L.to_world((0.5, 0.5, 0), (5.5, 5.5))
    assert not w.collides(3.0, 1.45, 0.15) and w.collides(3.0, 4.0, 0.15)


def test_table_legs_seen_top_not():
    L = Layout(6, 4)
    L.table(3, 2, 1.2, 0.8)
    w = L.to_world((0.5, 0.5, 0), (5.5, 3.5))
    assert len(w.lidar_rects) == 4 and w.labels.count("table_top") == 1
    assert not w.collides(3, 2, 0.15)                   # robot fits under the middle of the table


def test_rack_low_board_is_blind_spot():
    L = Layout(6, 4)
    L.rack(2, 1, 2.0, 0.6, levels=3, first_board=0.12)
    w = L.to_world((0.5, 3.5, 0), (5.5, 3.5))
    boards = [i for i, lab in enumerate(w.labels) if lab == "rack_beam"]
    posts = [i for i, lab in enumerate(w.labels) if lab == "rack_post"]
    body = set(w.body_box_index.tolist())
    assert boards[0] in body                            # robot hits the low board ...
    seen = {tuple(r) for r in w.lidar_rects.tolist()}
    assert tuple(w.boxes[boards[0]][[0, 1, 3, 4]]) not in seen   # ... the LiDAR cannot see it
    assert all(tuple(w.boxes[p][[0, 1, 3, 4]]) in seen for p in posts)


def test_rooms_roundtrip():
    L = Layout(6, 4)
    L.room(0, 0, 3, 4, "kitchen", "tile")
    L.table(1.5, 2, 1.0, 0.8)
    w = world_from_dict(world_to_dict(L.to_world((0.3, 0.3, 0), (5.5, 3.5))))
    assert w.rooms[0]["name"] == "kitchen" and w.rooms[0]["floor"] == "tile"
    assert w.rooms[0]["rect"] == [0, 0, 3, 4]


def test_every_furniture_helper_builds():
    L = Layout(20, 14)
    for i, fn in enumerate(["chair", "office_chair", "stool", "plant", "bin", "iv_pole", "pallet"]):
        getattr(L, fn)(1 + 2 * i, 1)
    L.sofa(2, 4, 2.0, 0.9); L.bed(6, 4, 1.4, 2.0); L.hospital_bed(10, 4); L.desk(14, 4, 1.4, 0.7)
    L.counter(2, 8, 3, 0.6); L.trolley(8, 8); L.glass_wall(10, 7, 14, 7); L.partition(15, 8, 18, 8)
    L.shelf(2, 11, 3, 0.4); L.freezer(8, 11, 2, 0.8)
    w = L.to_world((19, 13, 0), (18, 13))
    assert w.has_boxes and len(w.boxes) == len(w.labels) == len(w.materials)
    assert "glass" in w.materials
    assert (w.boxes[:, 3] > w.boxes[:, 0]).all() and (w.boxes[:, 5] > w.boxes[:, 2]).all()
