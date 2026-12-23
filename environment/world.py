"""2D world: arena, static rectangular obstacles, optional moving obstacles,
random map generation with a guaranteed collision-free route."""
import math
from collections import deque

import numpy as np

from environment.geometry import circle_hits_circles, circle_hits_rects, circle_outside_bounds


class World:
    def __init__(self, width, height, rects, start, goal, movers=None, mover_radius=0.2, timed=None,
                 boxes=None, materials=None, labels=None, body_height=0.22, lidar_height=0.18):
        self.width, self.height = width, height
        # Optional 3D boxes [xmin, ymin, zmin, xmax, ymax, zmax] (+ material, label). With boxes the
        # static 2D obstacles are DERIVED: body rects (boxes overlapping [0, body_height]) for
        # collision, LiDAR rects (solid boxes crossing lidar_height) for the scan plane.
        self.body_height, self.lidar_height = float(body_height), float(lidar_height)
        self.boxes = np.zeros((0, 6))
        self.materials, self.labels = [], []
        self._lidar_static = None
        self.glass_rects = np.zeros((0, 4))
        self.body_box_index = np.zeros(0, dtype=int)
        self.rooms = []                       # 3D places: [{name, rect [x0,y0,x1,y1], floor}]
        self.mover_routes = None              # 3D places: per mover, a list of (x, y) waypoints
        self.mover_yields = None              # 3D places: per mover, does this person give way to the robot?
        self.robot_xy = None                  # set by the backend each sub-step (people react to the robot)
        self.robot_radius = 0.15
        self.target = None                    # object task: {label, box, rect}
        self.place = None                     # 3D places: {name, seed, difficulty, task}
        # timed rows: [xmin, ymin, xmax, ymax, t_on, t_off] - obstacles that exist only for
        # t_on <= t < t_off (temporary blockages). `rects` = static + currently active timed.
        self.timed = np.zeros((0, 6)) if timed is None else np.asarray(timed, dtype=np.float64).reshape(-1, 6)
        self.time = 0.0
        self.rects = rects
        if boxes is not None and len(boxes):
            self.set_boxes(boxes, materials, labels)
        self.start = start                    # (x, y, theta)
        self.goal = goal                      # (x, y)
        # movers rows: [x, y, vx, vy]
        self.movers = np.zeros((0, 4)) if movers is None else np.asarray(movers, dtype=np.float64)
        self.mover_radius = mover_radius

    @property
    def rects(self):
        return self._active

    @rects.setter
    def rects(self, value):
        """Setting rects replaces the STATIC obstacles; active timed obstacles are re-added."""
        self.static_rects = np.asarray(value, dtype=np.float64).reshape(-1, 4)
        self._refresh_active()

    @property
    def has_boxes(self):
        return len(self.boxes) > 0

    def set_boxes(self, boxes, materials=None, labels=None):
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
        self.boxes = b
        self.materials = list(materials) if materials is not None else ["solid"] * len(b)
        self.labels = list(labels) if labels is not None else ["box"] * len(b)
        glass = np.array([m == "glass" for m in self.materials], dtype=bool)
        body = (b[:, 2] < self.body_height) & (b[:, 5] > 0)
        plane = (b[:, 2] <= self.lidar_height) & (self.lidar_height <= b[:, 5])
        self.body_box_index = np.flatnonzero(body)
        self._lidar_static = b[plane & ~glass][:, [0, 1, 3, 4]].copy()
        self.glass_rects = b[plane & glass][:, [0, 1, 3, 4]].copy()
        self.rects = b[body][:, [0, 1, 3, 4]]

    @property
    def lidar_rects(self):
        """What the LiDAR scan plane can hit. Without boxes this IS `rects` (old worlds unchanged)."""
        return self._lidar_active if self._lidar_static is not None else self._active

    def _refresh_active(self):
        if len(self.timed) == 0:
            self._active = self.static_rects
            self._active_mask = None
            self._lidar_active = self._lidar_static
            return
        mask = (self.timed[:, 4] <= self.time) & (self.time < self.timed[:, 5])
        self._active_mask = mask
        self._active = np.vstack([self.static_rects, self.timed[mask, :4]]) if mask.any() else self.static_rects
        if self._lidar_static is not None:
            self._lidar_active = np.vstack([self._lidar_static, self.timed[mask, :4]]) if mask.any() else self._lidar_static

    def advance_time(self, dt):
        self.time += dt
        if len(self.timed):
            mask = (self.timed[:, 4] <= self.time) & (self.time < self.timed[:, 5])
            if self._active_mask is None or (mask != self._active_mask).any():
                self._refresh_active()

    @property
    def mover_circles(self):
        if len(self.movers) == 0:
            return np.zeros((0, 3))
        return np.column_stack([self.movers[:, :2], np.full(len(self.movers), self.mover_radius)])

    def collides(self, x, y, r, include_movers=True):
        if circle_outside_bounds(x, y, r, self.width, self.height):
            return True
        if circle_hits_rects(x, y, r, self.rects):
            return True
        return include_movers and circle_hits_circles(x, y, r, self.mover_circles)

    def step_movers(self, dt):
        """Advance world time (timed obstacles) and move dynamic obstacles; movers
        bounce off walls and obstacles."""
        self.advance_time(dt)
        if self.mover_routes:
            self._follow_routes(dt)
            return
        r = self.mover_radius
        for m in self.movers:
            for axis in (0, 1):
                old = m[axis]
                m[axis] += m[2 + axis] * dt
                if circle_outside_bounds(m[0], m[1], r, self.width, self.height) or \
                        circle_hits_rects(m[0], m[1], r, self.rects):
                    m[axis] = old
                    m[2 + axis] *= -1

    def _follow_routes(self, dt):
        """3D places: people walk their waypoint loop (routes are planned collision-free)."""
        idx = getattr(self, "_route_idx", None)
        if idx is None or len(idx) != len(self.movers):
            idx = self._route_idx = [0] * len(self.movers)
        waited = getattr(self, "_waited", None)
        if waited is None or len(waited) != len(self.movers):
            waited = self._waited = [0.0] * len(self.movers)
        yields = getattr(self, "mover_yields", None)
        robot = getattr(self, "robot_xy", None)
        for i, m in enumerate(self.movers):
            route = self.mover_routes[i]
            if not route:
                continue
            speed = math.hypot(m[2], m[3])
            step = speed * dt
            if robot is not None and yields is not None and i < len(yields) and yields[i] \
                    and self._robot_in_the_way(m, route[idx[i] % len(route)], step, robot):
                waited[i] += dt
                if waited[i] > self.YIELD_PATIENCE_S and len(route) > 1:   # robot isn't moving: go back the way they came
                    self.mover_routes[i] = route = route[::-1]
                    idx[i] = (len(route) - idx[i]) % len(route)
                    waited[i] = 0.0
                continue
            waited[i] = 0.0
            while step > 1e-12:
                tx, ty = route[idx[i] % len(route)]
                d = math.hypot(tx - m[0], ty - m[1])
                if d <= step:
                    m[0], m[1] = tx, ty
                    step -= d
                    idx[i] = (idx[i] + 1) % len(route)
                    if d < 1e-9 and len(route) == 1:
                        break
                else:
                    ux, uy = (tx - m[0]) / d, (ty - m[1]) / d
                    m[0] += ux * step
                    m[1] += uy * step
                    m[2], m[3] = ux * speed, uy * speed
                    step = 0.0

    YIELD_CLEARANCE = 0.15     # m of space a yielding person keeps from the robot
    YIELD_PATIENCE_S = 3.0     # then they turn back

    def _robot_in_the_way(self, m, target, step, robot):
        """Would this person's next step bring them closer than the clearance to the robot?"""
        d = math.hypot(target[0] - m[0], target[1] - m[1])
        if d < 1e-9:
            return False
        s = min(step, d)
        nx, ny = m[0] + (target[0] - m[0]) / d * s, m[1] + (target[1] - m[1]) / d * s
        near = self.mover_radius + self.robot_radius + self.YIELD_CLEARANCE
        now = math.hypot(m[0] - robot[0], m[1] - robot[1])
        nxt = math.hypot(nx - robot[0], ny - robot[1])
        return nxt < near and nxt < now

    def occupancy_grid(self, resolution, inflation=0.0):
        """Boolean grid (rows = y, cols = x); True = blocked for a robot centre.
        Static obstacles only: this is the 'known map' given to classical planners."""
        nx = int(math.ceil(self.width / resolution))
        ny = int(math.ceil(self.height / resolution))
        xs = (np.arange(nx) + 0.5) * resolution
        ys = (np.arange(ny) + 0.5) * resolution
        X, Y = np.meshgrid(xs, ys)
        occ = (X < inflation) | (Y < inflation) | (X > self.width - inflation) | (Y > self.height - inflation)
        for xmin, ymin, xmax, ymax in self.rects:
            cx = np.clip(X, xmin, xmax)
            cy = np.clip(Y, ymin, ymax)
            occ |= (cx - X) ** 2 + (cy - Y) ** 2 <= inflation ** 2
        return occ


def _cell(p, resolution, shape):
    return (min(int(p[1] / resolution), shape[0] - 1), min(int(p[0] / resolution), shape[1] - 1))


def grid_reachable(occ, a, b):
    if occ[a] or occ[b]:
        return False
    seen = np.zeros_like(occ, dtype=bool)
    seen[a] = True
    q = deque([a])
    while q:
        r, c = q.popleft()
        if (r, c) == b:
            return True
        for nr, nc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= nr < occ.shape[0] and 0 <= nc < occ.shape[1] and not occ[nr, nc] and not seen[nr, nc]:
                seen[nr, nc] = True
                q.append((nr, nc))
    return False


def generate_world(wcfg, robot_radius, rng, density=None, num_movers=None, num_obstacles=None):
    """Random map. Obstacles are placed until the covered area reaches the target
    density; start/goal are sampled in free space and must be connected."""
    density = wcfg.obstacle_density if density is None else density
    # num_obstacles (optional): place exactly this many rectangles instead of filling to a density
    num_movers = wcfg.num_moving_obstacles if num_movers is None else num_movers
    W, H = wcfg.width, wcfg.height
    smin, smax = wcfg.obstacle_size
    check_res = 0.1

    for _ in range(200):
        rects = []
        covered = np.zeros((int(H / check_res), int(W / check_res)), dtype=bool)
        while (len(rects) < num_obstacles) if num_obstacles is not None else (covered.mean() < density):
            w, h = rng.uniform(smin, smax, size=2)
            x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
            rects.append([x, y, x + w, y + h])
            covered[int(y / check_res):int(math.ceil((y + h) / check_res)),
                    int(x / check_res):int(math.ceil((x + w) / check_res))] = True
        world = World(W, H, rects, None, None, mover_radius=wcfg.moving_obstacle_radius)

        clearance = max(wcfg.start_goal_clearance, robot_radius)
        free = _sample_free_points(world, clearance, rng, 200)
        if len(free) < 2:
            continue
        occ = world.occupancy_grid(check_res, inflation=robot_radius + 0.02)
        for _ in range(50):
            i, j = rng.choice(len(free), size=2, replace=False)
            s, g = free[i], free[j]
            if math.dist(s, g) < wcfg.min_start_goal_dist:
                continue
            if grid_reachable(occ, _cell(s, check_res, occ.shape), _cell(g, check_res, occ.shape)):
                world.start = (s[0], s[1], rng.uniform(-math.pi, math.pi))
                world.goal = (g[0], g[1])
                world.movers = _spawn_movers(world, num_movers, wcfg.moving_obstacle_speed, rng)
                return world
    raise RuntimeError("Could not generate a solvable map; lower the obstacle density.")


def _sample_free_points(world, clearance, rng, n):
    pts = rng.uniform([clearance, clearance], [world.width - clearance, world.height - clearance], size=(n, 2))
    return [tuple(p) for p in pts if not world.collides(p[0], p[1], clearance, include_movers=False)]


def _spawn_movers(world, n, speed, rng, p_targeted=0.0):
    """n movers at free positions away from start and goal. Random headings; with probability
    p_targeted a mover instead heads for a point on the start-goal line (crossing the robot's
    path) or straight at the start (head-on), like a person walking through. `speed` is a number
    or a (lo, hi) range drawn per mover. p_targeted = 0 keeps the original RNG sequence."""
    movers = []
    r = world.mover_radius
    for _ in range(n * 50):
        if len(movers) == n:
            break
        x, y = rng.uniform(r, world.width - r), rng.uniform(r, world.height - r)
        if world.collides(x, y, r, include_movers=False):
            continue
        if math.dist((x, y), world.start[:2]) < 1.0 or math.dist((x, y), world.goal) < 0.8:
            continue
        a = rng.uniform(-math.pi, math.pi)
        sp = speed
        if p_targeted > 0:
            sp = rng.uniform(*speed) if np.ndim(speed) else speed
            if rng.random() < p_targeted:
                sx, sy = world.start[:2]
                f = rng.uniform(0.15, 0.85) if rng.random() < 0.7 else 0.0
                tx, ty = sx + f * (world.goal[0] - sx), sy + f * (world.goal[1] - sy)
                a = math.atan2(ty - y, tx - x)
        elif np.ndim(speed):
            sp = rng.uniform(*speed)
        movers.append([x, y, sp * math.cos(a), sp * math.sin(a)])
    return np.array(movers).reshape(-1, 4)
