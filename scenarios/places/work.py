"""Workplaces: warehouse (20 x 14 m), office (16 x 12 m), classroom (10 x 8 m).

Warehouse hazards: empty EUR pallets and parked pallet-jack forks (below the scan plane), rack
beams at 0.12 m (below) or 0.19 m (above the plane), a glass-fronted site office (normal+).
Office hazards: office-chair star bases (below), desk tops, a glass meeting room (normal+).
Classroom hazards: rows of desks and chairs with thin legs, bags on the floor (below).
"""
from scenarios.places.builder import door_walls, scatter, spot


def warehouse(L, rng, D):
    dw = D["door"] + 0.6                          # wide doors for forklifts
    L.room(0, 0, 16, 10, "racking", "concrete")
    L.room(16, 0, 20, 10, "loading dock", "concrete")
    L.room(0, 10, 5, 14, "site office", "carpet")
    L.room(5, 10, 20, 14, "packing", "concrete")
    office_glass = D["glass"]
    if office_glass:
        L.glass_wall(5, 10, 5, 14, doors=[(rng.uniform(10.5, 12.5), D["door"])])
        L.glass_wall(0, 10, 5, 10)
        if not hasattr(L, "keepout"):
            L.keepout = []
        L.keepout.append((4.0, 10.0, 6.0, 14.0))
    else:
        door_walls(L, 5, 10, 5, 14, [(rng.uniform(10.5, 12.5), D["door"])])
        door_walls(L, 0, 10, 5, 10, [])
    door_walls(L, 5, 10, 20, 10, [(rng.uniform(6.0, 9.0), dw), (rng.uniform(12.0, 15.0), dw)])
    aisle = 2.2 if D["door"] >= 0.9 else 1.5
    y, row = 0.6, 0
    while y + 0.9 < 9.0:
        first = 0.19 if row % 2 else 0.12            # alternate: just above / below the scan plane
        x = 0.6
        while x < 13.5:
            seg = min(float(rng.choice([2.7, 5.4])), 15.0 - x)
            if seg >= 2.0:
                L.rack(x, y, seg, 0.9, levels=4, first_board=first)
            x += seg + float(rng.choice([1.2, 1.8]))       # cross aisles
        y += 0.9 + aisle
        row += 1
    dock = (16.2, 0.3, 19.7, 9.7)
    for _ in range(int(round(4 * D["clutter"]))):
        p = spot(L, dock, 1.2, 0.8, rng, gap=0.6)
        if p:
            L.pallet(*p, load=float(rng.choice([0.0, 0.0, 0.9])))
    for _ in range(int(round(1 + D["clutter"]))):
        p = spot(L, dock, 0.6, 1.0, rng, gap=0.6)
        if p:
            L.fork(*p)
    for _ in range(int(round(3 * D["clutter"]))):              # empty pallets left in aisles
        p = spot(L, (0.3, 0.3, 15.7, 9.7), 1.2, 0.8, rng, gap=0.9)
        if p:
            L.pallet(*p)
    for _ in range(3):
        p = spot(L, (5.3, 10.3, 19.7, 13.7), 1.8, 0.8, rng, gap=0.8)
        if p:
            L.table(*p, 1.8, 0.8, h=0.9)                         # packing benches
    p = spot(L, (0.2, 10.2, 4.8, 13.8), 1.4, 1.3, rng, gap=0.4)
    if p:
        L.desk(p[0], p[1] - 0.3, 1.4, 0.7)
        L.office_chair(p[0], p[1] + 0.4)
    scatter(L, (5.3, 10.3, 19.7, 13.7), rng, 2 * D["clutter"], [("pallet", 1.2, 0.8), ("bin", 0.3, 0.3)])


def office(L, rng, D):
    dw = D["door"]
    L.room(0, 0, 11, 12, "open-plan office", "carpet")
    L.room(11, 0, 16, 5, "meeting room", "carpet")
    L.room(11, 5, 16, 8, "kitchenette", "tile")
    L.room(11, 8, 16, 12, "manager's office", "wood")
    if D["glass"]:
        L.glass_wall(11, 0, 11, 5, doors=[(rng.uniform(1.0, 3.5), dw)])
        if not hasattr(L, "keepout"):
            L.keepout = []
        L.keepout.append((10.0, 0.0, 12.0, 5.0))
    else:
        door_walls(L, 11, 0, 11, 5, [(rng.uniform(1.0, 3.5), dw)])
    door_walls(L, 11, 5, 11, 12, [(rng.uniform(5.5, 6.8), dw), (rng.uniform(9.0, 10.8), dw)])
    door_walls(L, 11, 5, 16, 5, [])
    door_walls(L, 11, 8, 16, 8, [])
    # desk clusters: 2 x 2 desks facing each other, office chairs behind
    clusters = int(round(4 * min(1.3, D["clutter"] + 0.3)))
    for _ in range(clusters):
        p = spot(L, (0.3, 0.3, 10.6, 11.7), 2.8, 2.6, rng, gap=0.5)
        if not p:
            continue
        cx, cy = p
        for sx in (-0.7, 0.7):
            for sy, cdy in ((-0.35, -0.95), (0.35, 0.95)):
                L.desk(cx + sx, cy + sy, 1.4, 0.7)
                L.office_chair(cx + sx, cy + cdy)
        L.partition(cx - 1.4, cy, cx + 1.4, cy)
    scatter(L, (0.3, 0.3, 10.6, 11.7), rng, 3 * D["clutter"], [("plant", 0.6, 0.6), ("bin", 0.3, 0.3)])
    L.table(13.5, 2.5, 2.4, 1.0)
    for dx in (-0.8, 0.0, 0.8):
        L.office_chair(13.5 + dx, 1.5)
        L.office_chair(13.5 + dx, 3.5)
    L.counter(13.5, 7.6, 3.0, 0.6)
    p = spot(L, (11.2, 8.2, 15.8, 11.8), 1.4, 1.3, rng, gap=0.4)
    if p:
        L.desk(p[0], p[1] - 0.3, 1.4, 0.7)
        L.office_chair(p[0], p[1] + 0.4)
    L.plant(15.5, 11.5)


def classroom(L, rng, D):
    dw = D["door"]
    L.room(0, 0, 10, 6.5, "classroom", "linoleum")
    L.room(0, 6.5, 10, 8, "corridor", "linoleum")
    door_walls(L, 0, 6.5, 10, 6.5, [(rng.uniform(0.5, 1.5), dw), (rng.uniform(7.5, 8.6), dw)])
    rows, cols = (3, 3) if D["clutter"] < 1 else (4, 4) if D["clutter"] < 1.5 else (4, 5)
    xs = [1.4 + i * (7.0 / max(1, cols - 1)) for i in range(cols)]
    for r in range(rows):
        y = 1.0 + r * 1.3
        for x in xs:
            jitter = rng.uniform(-0.1, 0.1)
            L.desk(x + jitter, y, 1.1, 0.5)
            L.chair(x + jitter, y + 0.55, facing=-1.5708)
    L.desk(5.0, 5.7, 1.6, 0.7)                                   # teacher's desk
    L.office_chair(5.0, 6.15)
    L.counter(9.5, 3.0, 0.5, 2.0, h=1.8)                         # cupboard
    scatter(L, (0.3, 0.3, 9.7, 6.2), rng, 3 * D["clutter"], [("toy", 0.3, 0.25), ("bin", 0.3, 0.3)])
