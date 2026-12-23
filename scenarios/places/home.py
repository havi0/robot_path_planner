"""Homes: apartment (10 x 8 m) and family house (14 x 10 m).

Layout: fixed room plan with randomised door positions and furniture placement. Home hazards:
table tops and chair seats (robot drives under, legs are thin), a raised sofa frame at 0.20 m
(above the scan plane, below the robot's top - the classic robot-vacuum trap), toys and
shoeboxes on the floor (below the plane), a glass balcony door / room divider (normal+).
"""
from scenarios.places.builder import door_walls, scatter, spot


def _inset(r, m=0.08):
    return (r[0] + m, r[1] + m, r[2] - m, r[3] - m)


def _dining(L, room, rng, chairs=4):
    p = spot(L, room, 1.6, 1.6, rng, gap=0.5)
    if p is None:
        return
    cx, cy = p
    L.table(cx, cy, 1.2, 0.8)
    seats = [(-0.35, -0.6, 1.5708), (0.35, -0.6, 1.5708), (-0.35, 0.6, -1.5708), (0.35, 0.6, -1.5708)]
    for dx, dy, f in seats[:chairs]:
        L.chair(cx + dx, cy + dy, facing=f)


def _living(L, room, rng, D):
    x0, y0, x1, y1 = room
    p = spot(L, (x0, y0, x1, y0 + 1.6), 2.0, 0.9, rng, gap=0.3)
    if p:
        L.sofa(*p, 2.0, 0.9, raised=True)
        L.table(p[0], p[1] + 1.1, 1.0, 0.5, h=0.45)                 # coffee table
    p = spot(L, (x0, y1 - 0.8, x1, y1), 1.6, 0.45, rng, gap=0.3)
    if p:
        L.counter(*p, 1.6, 0.45, h=0.5)                               # TV unit
    if D["glass"]:
        gx = rng.uniform(x0 + 1.0, x1 - 2.5)
        gy = rng.uniform(y0 + 2.0, y1 - 1.5)
        L.glass_wall(gx, gy, gx + 1.4, gy)                            # glass room divider
    scatter(L, room, rng, 2 * D["clutter"], [("plant", 0.6, 0.6), ("toy", 0.25, 0.2), ("bin", 0.3, 0.3)])


def _kitchen(L, room, rng, D):
    x0, y0, x1, y1 = room
    L.counter((x0 + x1) / 2, y0 + 0.3, min(3.2, x1 - x0 - 0.4), 0.6)
    _dining(L, (x0, y0 + 1.0, x1, y1), rng)
    scatter(L, room, rng, 1.5 * D["clutter"], [("bin", 0.3, 0.3), ("toy", 0.25, 0.2)])


def _bedroom(L, room, rng, D, desk=True):
    x0, y0, x1, y1 = room
    p = spot(L, (x0, y1 - 2.2, x1, y1), 1.4, 2.0, rng, gap=0.3, margin=0.1)
    if p:
        L.bed(*p, 1.4, 2.0)
    p = spot(L, room, 1.2, 0.6, rng, gap=0.4)
    if p:
        L.counter(*p, 1.2, 0.6, h=2.0)                                 # wardrobe
    if desk:
        p = spot(L, room, 1.2, 1.3, rng, gap=0.4)
        if p:
            L.desk(p[0], p[1] - 0.3, 1.2, 0.6)
            L.office_chair(p[0], p[1] + 0.35)
    scatter(L, room, rng, 2 * D["clutter"], [("toy", 0.25, 0.2), ("plant", 0.6, 0.6)])


def _bathroom(L, room, rng, D):
    x0, y0, x1, y1 = room
    L.counter(x0 + 0.8, y1 - 0.35, 1.2, 0.5, h=0.85)                  # vanity
    scatter(L, room, rng, D["clutter"], [("bin", 0.3, 0.3)])


def apartment(L, rng, D):
    dw = D["door"]
    L.room(0, 0, 6, 5, "living room", "wood")
    L.room(6, 0, 10, 5, "kitchen", "tile")
    L.room(0, 5, 6, 8, "bedroom", "carpet")
    L.room(6, 5, 10, 8, "bathroom", "tile")
    door_walls(L, 6, 0, 6, 5, [(rng.uniform(1.0, 3.5), dw)])
    door_walls(L, 0, 5, 10, 5, [(rng.uniform(1.0, 4.5), dw), (rng.uniform(6.5, 8.5), dw)])
    door_walls(L, 6, 5, 6, 8, [])
    _living(L, _inset((0, 0, 6, 5)), rng, D)
    _kitchen(L, _inset((6, 0, 10, 5)), rng, D)
    _bedroom(L, _inset((0, 5, 6, 8)), rng, D)
    _bathroom(L, _inset((6, 5, 10, 8)), rng, D)


def house(L, rng, D):
    dw = D["door"]
    L.room(0, 0, 7, 5.5, "living room", "wood")
    L.room(7, 0, 14, 5.5, "kitchen & dining", "tile")
    L.room(0, 5.5, 14, 7, "hallway", "wood")
    L.room(0, 7, 5, 10, "bedroom", "carpet")
    L.room(5, 7, 8, 10, "bathroom", "tile")
    L.room(8, 7, 14, 10, "kids' room", "carpet")
    door_walls(L, 7, 0, 7, 5.5, [(rng.uniform(1.0, 4.0), dw + 0.4)])
    door_walls(L, 0, 5.5, 14, 5.5, [(rng.uniform(1.5, 5.0), dw), (rng.uniform(8.5, 12.0), dw)])
    door_walls(L, 0, 7, 14, 7, [(rng.uniform(1.0, 3.5), dw), (rng.uniform(5.5, 6.8), dw), (rng.uniform(9.0, 12.5), dw)])
    door_walls(L, 5, 7, 5, 10, [])
    door_walls(L, 8, 7, 8, 10, [])
    _living(L, _inset((0, 0, 7, 5.5)), rng, D)
    _kitchen(L, _inset((7, 0, 14, 5.5)), rng, D)
    _bedroom(L, _inset((0, 7, 5, 10)), rng, D, desk=False)
    _bathroom(L, _inset((5, 7, 8, 10)), rng, D)
    _bedroom(L, _inset((8, 7, 14, 10)), rng, D)
