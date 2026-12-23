"""Public places: hospital ward (18 x 10 m), restaurant (14 x 10 m), supermarket (18 x 12 m).

Hospital hazards: bed frames at 0.20 m (above the scan plane), IV-pole feet and trolleys'
lower decks, a glass nurses' station (normal+). Restaurant hazards: table tops, stool bases
(below), a bar with an overhanging top, a glass screen (normal+). Supermarket hazards:
bottom-shelf lips at 0.19 m (above), shopping trolleys, glass freezer doors.
"""
from scenarios.places.builder import door_walls, scatter, spot


def hospital_ward(L, rng, D):
    dw = D["door"] + 0.3                          # wide doors for beds
    L.room(0, 4, 18, 6, "corridor", "linoleum")
    for i, x in enumerate((0, 6, 12)):
        L.room(x, 0, x + 6, 4, f"patient room {i + 1}", "linoleum")
    L.room(0, 6, 9, 10, "ward bay", "linoleum")
    L.room(9, 6, 13, 10, "nurses' station", "linoleum")
    L.room(13, 6, 18, 10, "store", "linoleum")
    door_walls(L, 0, 4, 18, 4, [(rng.uniform(x + 1.0, x + 4.0), dw) for x in (0, 6, 12)])
    door_walls(L, 6, 0, 6, 4, [])
    door_walls(L, 12, 0, 12, 4, [])
    door_walls(L, 0, 6, 9, 6, [(rng.uniform(2.0, 6.5), dw)])
    if D["glass"]:
        L.glass_wall(9, 6, 13, 6, doors=[(rng.uniform(9.5, 11.5), D["door"])])
        if not hasattr(L, "keepout"):
            L.keepout = []
        L.keepout.append((9.0, 5.0, 13.0, 7.0))
    else:
        door_walls(L, 9, 6, 13, 6, [(rng.uniform(9.5, 11.5), D["door"])])
    door_walls(L, 13, 6, 18, 6, [(rng.uniform(14.0, 16.5), dw)])
    door_walls(L, 9, 6, 9, 10, [])
    door_walls(L, 13, 6, 13, 10, [])
    for x in (0, 6, 12):
        room = (x + 0.2, 0.2, x + 5.8, 3.8)
        p = spot(L, room, 0.95, 2.1, rng, gap=0.5)
        if p:
            L.hospital_bed(*p)
            L.iv_pole(p[0] + 0.75, p[1] + 0.6)
        p = spot(L, room, 0.44, 0.44, rng, gap=0.4)
        if p:
            L.chair(*p)
        scatter(L, room, rng, D["clutter"], [("bin", 0.3, 0.3), ("trolley", 0.9, 0.55)])
    for bx in (1.5, 4.5, 7.5)[: 2 + int(D["clutter"] >= 1)]:
        L.hospital_bed(bx, 8.7)
        L.iv_pole(bx + 0.75, 8.2)
    L.counter(11.0, 9.3, 3.2, 0.7, h=1.05, overhang=0.1)
    L.office_chair(11.0, 8.4)
    p = spot(L, (13.2, 6.2, 17.8, 9.8), 2.0, 0.5, rng, gap=0.4)
    if p:
        L.shelf(p[0] - 1.0, p[1] - 0.25, 2.0, 0.5)
    for _ in range(int(round(2 * D["clutter"]))):              # parked trolleys / IV poles in the corridor
        p = spot(L, (0.3, 4.1, 17.7, 5.9), 0.9, 0.55, rng, gap=1.2)
        if p:
            (L.trolley if rng.random() < 0.6 else L.iv_pole)(*p)


def restaurant(L, rng, D):
    dw = D["door"]
    L.room(0, 0, 10, 10, "dining room", "wood")
    L.room(10, 0, 14, 7, "kitchen", "tile")
    L.room(10, 7, 14, 10, "restrooms", "tile")
    door_walls(L, 10, 0, 10, 10, [(rng.uniform(1.0, 5.0), dw + 0.2), (rng.uniform(7.5, 8.8), dw)])
    door_walls(L, 10, 7, 14, 7, [])
    L.counter(4.0, 9.3, 5.0, 0.6, h=1.05, overhang=0.15)       # bar with overhanging top
    for i in range(6):
        L.stool(2.0 + i * 0.8, 8.55)
    n_tables = int(round(5 * min(1.5, D["clutter"] + 0.4)))
    for _ in range(n_tables):
        p = spot(L, (0.3, 0.3, 9.6, 7.8), 1.7, 1.7, rng, gap=0.45)
        if not p:
            continue
        cx, cy = p
        if rng.random() < 0.5:
            L.table(cx, cy, 0.8, 0.8)
            for dx, dy, f in ((0, -0.55, 1.5708), (0, 0.55, -1.5708), (-0.55, 0, 0.0), (0.55, 0, 3.1416)):
                L.chair(cx + dx, cy + dy, facing=f)
        else:
            L.table(cx, cy, 1.2, 0.8)
            for dx, dy, f in ((-0.3, -0.6, 1.5708), (0.3, -0.6, 1.5708), (-0.3, 0.6, -1.5708), (0.3, 0.6, -1.5708)):
                L.chair(cx + dx, cy + dy, facing=f)
    if D["glass"]:
        gx = rng.uniform(1.0, 6.5)
        L.glass_wall(gx, 7.9, gx + 2.0, 7.9)                    # glass screen by the bar
    scatter(L, (0.3, 0.3, 9.6, 7.8), rng, 2 * D["clutter"], [("plant", 0.6, 0.6)])
    L.counter(12.0, 0.4, 3.4, 0.6)
    L.counter(13.6, 3.5, 0.6, 3.0)
    L.counter(12.0, 3.5, 1.6, 0.9)                              # kitchen island
    scatter(L, (10.2, 0.2, 13.8, 6.8), rng, D["clutter"], [("bin", 0.3, 0.3), ("trolley", 0.9, 0.55)])
    L.counter(12.0, 9.6, 3.0, 0.5, h=0.85)


def supermarket(L, rng, D):
    dw = D["door"] + 0.6
    L.room(0, 0, 18, 8.6, "shop floor", "tile")
    L.room(0, 8.6, 6, 12, "storeroom", "concrete")
    L.room(6, 8.6, 18, 12, "checkouts", "tile")
    door_walls(L, 0, 8.6, 6, 8.6, [(rng.uniform(1.5, 4.0), D["door"] + 0.3)])
    door_walls(L, 6, 8.6, 6, 12, [])
    door_walls(L, 6, 8.6, 18, 8.6, [(rng.uniform(7.0, 9.5), dw), (rng.uniform(12.0, 15.5), dw)])
    aisle = 2.0 if D["door"] >= 0.9 else 1.4
    x = 1.0
    while x + 1.0 < 15.5:
        length = float(rng.uniform(4.5, 6.0))
        y0 = float(rng.uniform(1.0, 7.6 - length))
        L.shelf(x, y0, 0.5, length, lip=False)              # gondola back-to-back pair
        L.add([x - 0.12, y0, 0.19, x, y0 + length, 0.25], "solid", "shelf_lip")
        L.shelf(x + 0.5, y0, 0.5, length, lip=False)
        L.add([x + 1.0, y0, 0.19, x + 1.12, y0 + length, 0.25], "solid", "shelf_lip")
        x += 1.0 + aisle
    if D["glass"]:
        L.freezer(16.2, 0.3, 1.6, 0.8)
        L.freezer(16.2, 3.0, 1.6, 0.8)
    else:
        L.counter(17.0, 2.0, 1.4, 3.0, h=1.0)
    for i in range(3):
        L.counter(8.0 + i * 3.0, 10.6, 0.7, 2.0, h=0.9)            # checkout lanes
    for _ in range(int(round(3 * D["clutter"]))):
        p = spot(L, (0.3, 0.3, 17.7, 8.3), 0.9, 0.55, rng, gap=1.0)
        if p:
            L.trolley(*p)
    for _ in range(3):
        p = spot(L, (0.2, 8.8, 5.8, 11.8), 1.2, 0.8, rng, gap=0.6)
        if p:
            L.pallet(*p, load=float(rng.choice([0.0, 1.0])))
    scatter(L, (6.2, 8.8, 17.8, 11.8), rng, D["clutter"], [("bin", 0.3, 0.3), ("trolley", 0.9, 0.55)])
