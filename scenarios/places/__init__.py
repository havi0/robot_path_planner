"""Real-life indoor places for 3D LiDAR navigation research.

generate_place(name, seed, difficulty) -> World with 3D boxes, rooms, people on routes, and a
start and goal in different rooms that the robot's footprint can always reach.

Difficulty: easy = less clutter, no people, no glass, 0.9 m doorways; normal = clutter, 2 people,
glass; hard = 1.6x clutter, 5 people, glass, 0.7 m doorways.
"""
from collections import deque

import numpy as np

from scenarios.places.builder import Layout

DIFFICULTY = {
    "easy": {"clutter": 0.5, "people": 0, "distracted": 0, "glass": False, "door": 0.9},
    "normal": {"clutter": 1.0, "people": 2, "distracted": 0, "glass": True, "door": 0.9},
    "hard": {"clutter": 1.6, "people": 5, "distracted": 2, "glass": True, "door": 0.7},   # distracted: don't give way
}
PERSON_RADIUS = 0.25
GRID = 0.1


from scenarios.places import home, public, work  # noqa: E402

PLACES = {
    "apartment": dict(size=(10, 8), title="Apartment", palette="home", build=home.apartment),
    "house": dict(size=(14, 10), title="Family house", palette="home", build=home.house),
    "warehouse": dict(size=(20, 14), title="Warehouse", palette="warehouse", build=work.warehouse),
    "hospital_ward": dict(size=(18, 10), title="Hospital ward", palette="hospital", build=public.hospital_ward),
    "office": dict(size=(16, 12), title="Office", palette="office", build=work.office),
    "restaurant": dict(size=(14, 10), title="Restaurant", palette="restaurant", build=public.restaurant),
    "supermarket": dict(size=(18, 12), title="Supermarket", palette="supermarket", build=public.supermarket),
    "classroom": dict(size=(10, 8), title="Classroom", palette="school", build=work.classroom),
}


# Sensible "go to the ..." targets per place (labels the place always contains).
OBJECT_TARGETS = {
    "apartment": ["table_top", "sofa_base", "bed_base", "counter"],
    "house": ["table_top", "sofa_base", "bed_base", "counter"],
    "warehouse": ["pallet", "rack_post", "table_top"],
    "hospital_ward": ["bed_frame", "counter", "iv_pole"],
    "office": ["desk_top", "table_top", "counter"],
    "restaurant": ["table_top", "counter", "stool_seat"],
    "supermarket": ["counter", "shelf_side", "pallet"],
    "classroom": ["desk_top", "counter"],
}
OBJECT_REACH = 0.5            # success = robot centre within this distance of the object's footprint


def place_step_limit(world, base_steps, ref_width=6.0, ref_height=6.0):
    """Episode step limit for a 3D place: scaled by its diagonal vs the training map's (6 x 6 m),
    so a 20 x 14 m warehouse gets ~2.9x the steps. Old 2D worlds keep `base_steps`."""
    import math
    if not getattr(world, "has_boxes", False):
        return int(base_steps)
    return int(math.ceil(base_steps * max(1.0, math.hypot(world.width, world.height) / math.hypot(ref_width, ref_height))))


def _rect_dist(x, y, r):
    return float(np.hypot(x - np.clip(x, r[0], r[2]), y - np.clip(y, r[1], r[3])))


def object_reached(world, x, y):
    t = getattr(world, "target", None)
    return bool(t) and _rect_dist(x, y, t["rect"]) <= OBJECT_REACH


# ---------- grids ----------
def blocked_grid(width, height, rects, inflation, res=GRID):
    """True = a disc of radius `inflation` centred in the cell touches a rect or the boundary."""
    nx, ny = int(np.ceil(width / res)), int(np.ceil(height / res))
    xs, ys = (np.arange(nx) + 0.5) * res, (np.arange(ny) + 0.5) * res
    occ = np.zeros((ny, nx), dtype=bool)
    occ[:, (xs < inflation) | (xs > width - inflation)] = True
    occ[(ys < inflation) | (ys > height - inflation), :] = True
    for x0, y0, x1, y1 in rects:
        i0, i1 = max(0, int((x0 - inflation) / res)), min(nx, int(np.ceil((x1 + inflation) / res)))
        j0, j1 = max(0, int((y0 - inflation) / res)), min(ny, int(np.ceil((y1 + inflation) / res)))
        if i0 >= i1 or j0 >= j1:
            continue
        X, Y = np.meshgrid(xs[i0:i1], ys[j0:j1])
        dx, dy = np.clip(X, x0, x1) - X, np.clip(Y, y0, y1) - Y
        occ[j0:j1, i0:i1] |= dx * dx + dy * dy <= inflation * inflation
    return occ


def _cell(p, shape, res=GRID):
    return (min(max(int(p[1] / res), 0), shape[0] - 1), min(max(int(p[0] / res), 0), shape[1] - 1))


def _bfs(occ, a):
    """Distance-free BFS from cell a; returns parent map (-1 = unreached) as flat index array."""
    ny, nx = occ.shape
    parent = np.full(ny * nx, -1, dtype=np.int64)
    if occ[a]:
        return parent
    s = a[0] * nx + a[1]
    parent[s] = s
    q = deque([s])
    flat = occ.ravel()
    while q:
        c = q.popleft()
        cy, cx = divmod(c, nx)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = cy + dy, cx + dx
            if 0 <= yy < ny and 0 <= xx < nx:
                n = yy * nx + xx
                if parent[n] < 0 and not flat[n]:
                    parent[n] = c
                    q.append(n)
    return parent


def robot_grid(world, robot_radius):
    return blocked_grid(world.width, world.height, world.static_rects, robot_radius + 0.02)


def place_reachable(world, robot_radius):
    occ = robot_grid(world, robot_radius)
    par = _bfs(occ, _cell(world.start, occ.shape))
    g = _cell(world.goal, occ.shape)
    return bool(par[g[0] * occ.shape[1] + g[1]] >= 0)


def _path(parent, nx, b, res=GRID):
    """Cells from the BFS root to b, as (x, y) points every ~0.8 m, plus corners."""
    c = b[0] * nx + b[1]
    if parent[c] < 0:
        return None
    cells = [c]
    while parent[c] != c:
        c = int(parent[c])
        cells.append(c)
    cells.reverse()
    pts = [((cc % nx + 0.5) * res, (cc // nx + 0.5) * res) for cc in cells]
    keep = [pts[0]]
    for i in range(1, len(pts) - 1):
        (ax, ay), (bx, by), (cx, cy) = pts[i - 1], pts[i], pts[i + 1]
        corner = (bx - ax, by - ay) != (cx - bx, cy - by)
        if corner or np.hypot(bx - keep[-1][0], by - keep[-1][1]) >= 0.8:
            keep.append(pts[i])
    keep.append(pts[-1])
    return keep


def _free_point_in(rect, occ, rng, margin=0.3, tries=200):
    x0, y0, x1, y1 = rect
    for _ in range(tries):
        p = (rng.uniform(x0 + margin, x1 - margin), rng.uniform(y0 + margin, y1 - margin))
        if not occ[_cell(p, occ.shape)]:
            return p
    return None


# ---------- generation ----------
def generate_place(name, seed, difficulty="normal", robot_radius=0.15, max_tries=40,
                   body_height=0.22, lidar_height=0.18, task="point", target_label=None, goal_radius=0.3):
    if name not in PLACES:
        raise ValueError(f"unknown place {name!r}; choose from {sorted(PLACES)}")
    if difficulty not in DIFFICULTY:
        raise ValueError(f"unknown difficulty {difficulty!r}; choose from {list(DIFFICULTY)}")
    spec, D = PLACES[name], DIFFICULTY[difficulty]
    for k in range(max_tries):
        rng = np.random.default_rng(int(seed) + 1000 * k)
        L = Layout(*spec["size"])
        spec["build"](L, rng, D)
        w = L.to_world((0, 0, 0), (0, 0), body_height=body_height, lidar_height=lidar_height)
        if task == "object" and target_label not in w.labels:
            if k < 3:
                continue
            raise ValueError(f"{name} has no {target_label!r}; try one of {OBJECT_TARGETS.get(name)}")
        if _place_start_goal(w, rng, robot_radius) and \
                (task != "object" or _object_goal(w, rng, robot_radius, target_label, goal_radius)) and \
                _add_people(w, rng, D["people"]):
            w.place = {"name": name, "seed": int(seed), "difficulty": difficulty, "task": task}
            w.mover_yields = [i >= D["distracted"] for i in range(len(w.movers))]   # no RNG: layouts unchanged
            w.robot_radius = robot_radius
            return w
    raise RuntimeError(f"could not build a reachable {name} (seed {seed}, {difficulty})")


def _place_start_goal(w, rng, robot_radius):
    occ = blocked_grid(w.width, w.height, w.static_rects, robot_radius + 0.05)
    rooms = [r for r in w.rooms if r.get("walkable", True)]
    order = rng.permutation(len(rooms))
    for i in order[:4]:
        s = _free_point_in(rooms[i]["rect"], occ, rng)
        if s is None:
            continue
        par = _bfs(occ, _cell(s, occ.shape))
        others = [j for j in rng.permutation(len(rooms)) if j != i]
        for j in others:
            for _ in range(15):
                g = _free_point_in(rooms[j]["rect"], occ, rng, tries=40)
                if g is None:
                    break
                c = _cell(g, occ.shape)
                if par[c[0] * occ.shape[1] + c[1]] >= 0 and np.hypot(g[0] - s[0], g[1] - s[1]) >= 3.0:
                    w.start = (float(s[0]), float(s[1]), float(rng.uniform(-np.pi, np.pi)))
                    w.goal = (float(g[0]), float(g[1]))
                    w.start_room, w.goal_room = rooms[i]["name"], rooms[j]["name"]
                    return True
    return False


def _object_goal(w, rng, robot_radius, label, goal_radius):
    """Goal = the free, reachable point next to an object with `label` closest to the start.
    Preferred within OBJECT_REACH - goal_radius of the object (so reaching the goal circle always
    means the object is reached); else anywhere within OBJECT_REACH."""
    occ = blocked_grid(w.width, w.height, w.static_rects, robot_radius + 0.05)
    par = _bfs(occ, _cell(w.start, occ.shape))
    ny, nx = occ.shape
    ok = (par.reshape(ny, nx) >= 0) & ~occ
    ys, xs = np.nonzero(ok)
    cx, cy = (xs + 0.5) * GRID, (ys + 0.5) * GRID
    boxes = [i for i, lab in enumerate(w.labels) if lab == label]
    for i in rng.permutation(boxes):
        r = w.boxes[i][[0, 1, 3, 4]]
        d = np.hypot(cx - np.clip(cx, r[0], r[2]), cy - np.clip(cy, r[1], r[3]))
        for lim in (OBJECT_REACH - goal_radius, OBJECT_REACH - 0.05):
            near = d <= lim
            if near.any():
                j = np.argmin(np.where(near, np.hypot(cx - w.start[0], cy - w.start[1]), np.inf))
                if np.hypot(cx[j] - w.start[0], cy[j] - w.start[1]) < 1.0:
                    break
                w.goal = (float(cx[j]), float(cy[j]))
                w.target = {"label": label, "box": int(i), "rect": [float(v) for v in r]}
                return True
    return False


def _add_people(w, rng, n):
    """n people, each walking a loop through 3 points in different rooms on a collision-free
    route (planned around everything up to head height)."""
    if n == 0:
        w.movers = np.zeros((0, 4))
        w.mover_radius = PERSON_RADIUS
        return True
    b = w.boxes
    tall = b[(b[:, 2] < 1.6) & (b[:, 5] > 0)][:, [0, 1, 3, 4]]
    occ = blocked_grid(w.width, w.height, tall, PERSON_RADIUS + 0.05)
    movers, routes = [], []
    rooms = w.rooms
    for _ in range(n * 6):
        if len(movers) == n:
            break
        picks = rng.choice(len(rooms), size=min(3, len(rooms)), replace=False)
        pts = [_free_point_in(rooms[i]["rect"], occ, rng) for i in picks]
        if any(p is None for p in pts):
            continue
        if np.hypot(pts[0][0] - w.start[0], pts[0][1] - w.start[1]) < 1.5:
            continue
        route = []
        ok = True
        for a, c in zip(pts, pts[1:] + pts[:1]):
            par = _bfs(occ, _cell(a, occ.shape))
            seg = _path(par, occ.shape[1], _cell(c, occ.shape))
            if seg is None:
                ok = False
                break
            route.extend(seg[1:])
        if not ok or not route:
            continue
        speed = float(rng.uniform(0.3, 0.6))
        x, y = pts[0]
        dx, dy = route[0][0] - x, route[0][1] - y
        d = max(np.hypot(dx, dy), 1e-9)
        movers.append([x, y, dx / d * speed, dy / d * speed])
        routes.append([(float(px), float(py)) for px, py in route])
    if len(movers) < n:
        return False
    w.movers = np.asarray(movers, dtype=np.float64)
    w.mover_radius = PERSON_RADIUS
    w.mover_routes = routes
    w._route_idx = [0] * n
    return True
