"""Route guide: take the long way round when the direct way is too narrow.

The DQN policy only sees 24 beams and steers straight at the goal. Facing a gap that it can see
through but that is narrower than the robot, it keeps trying the gap and never gets through.

The route guide builds a map from the dense LiDAR scan as the robot drives (odometry frame),
grows every obstacle by the robot's radius plus a margin (so any gap narrower than the robot
closes), and plans with A* over that map, treating unseen space as free. Only while the straight
line to the goal is blocked on that map, the policy is shown a nearby point on the planned route
instead of the goal (direction to the point, distance = remaining route length). The real goal
is still used for success. No retraining: the policy already knows how to drive to a goal.

    core.route = RouteGuide(robot_radius)     # NavigationCore calls update() on every observation
"""
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from baselines.grid_planners import grid_search


class RouteGuide:
    def __init__(self, robot_radius, resolution=0.05, margin=0.03, comfort_margin=0.12, comfort_detour=1.3,
                 lookahead=0.8, replan_every=4, extent=24.0, window_margin=3.0, release_checks=2):
        # margin: extra clearance a gap needs to count as passable. comfort_margin: routes are planned
        # with this larger clearance when that costs at most comfort_detour x the length (a gap the
        # robot only just fits through is hard to drive through).
        self.radius, self.res, self.margin = robot_radius, resolution, margin
        self.comfort_margin, self.comfort_detour = comfort_margin, comfort_detour
        self.lookahead, self.replan_every = lookahead, replan_every
        self.extent, self.window_margin, self.release_checks = extent, window_margin, release_checks
        self.reset()

    def reset(self):
        self.score = None            # per-cell evidence: > 0 = obstacle seen there
        self.origin = None
        self.path = []               # current route, world frame
        self.engaged = False
        self.waypoint = None
        self.steps, self.free_checks, self.plans = 0, 0, 0

    # ---------- map ----------
    def _start(self, pose, goal):
        n = int(self.extent / self.res)
        self.score = np.zeros((n, n), dtype=np.int8)
        cx, cy = (pose.x + goal[0]) / 2, (pose.y + goal[1]) / 2
        self.origin = (cx - self.extent / 2, cy - self.extent / 2)

    def _cells(self, xy):
        c = np.floor((xy - np.asarray(self.origin)) / self.res).astype(int)
        return c[:, 1], c[:, 0]          # row = y, col = x

    def _integrate(self, reading, pose):
        if reading.safety_ranges is not None:
            r, a = np.asarray(reading.safety_ranges, float), np.asarray(reading.safety_angles, float)
        else:
            r, a = np.asarray(reading.ranges, float), np.asarray(reading.angles, float)
        ok = np.isfinite(r)
        r, a = r[ok], a[ok] + pose.theta
        hit = r < reading.max_range - 1e-3
        n = self.score.shape[0]
        # free space along each ray (up to just before the return)
        t = np.arange(0.0, reading.max_range, self.res / 2)
        reach = np.where(hit, r - self.res, r)
        rr, tt = np.broadcast_arrays(reach[:, None], t[None, :])
        m = tt < rr
        aa = np.broadcast_to(a[:, None], m.shape)[m]
        xy = np.column_stack([pose.x + tt[m] * np.cos(aa), pose.y + tt[m] * np.sin(aa)])
        row, col = self._cells(xy)
        ins = (row >= 0) & (row < n) & (col >= 0) & (col < n)
        free = np.zeros_like(self.score, dtype=bool)
        free[row[ins], col[ins]] = True
        # returns
        xy = np.column_stack([pose.x + r[hit] * np.cos(a[hit]), pose.y + r[hit] * np.sin(a[hit])])
        row, col = self._cells(xy)
        ins = (row >= 0) & (row < n) & (col >= 0) & (col < n)
        occ = np.zeros_like(free)
        occ[row[ins], col[ins]] = True
        s = self.score.astype(np.int16)
        s[free & ~occ] -= 1
        s[occ] += 2
        self.score = np.clip(s, 0, 4).astype(np.int8)

    def mark_obstacle(self, x, y, radius=0.05):
        """Mark a spot the robot touched (bumper) as an obstacle, e.g. something the LiDAR missed.
        Marked cells start at full evidence, so it takes several clear scans to forget them."""
        if self.score is None:
            return
        k = int(math.ceil(radius / self.res))
        row, col = self._cells(np.array([[x, y]], float))
        r0, c0 = int(row[0]), int(col[0])
        n = self.score.shape[0]
        for dr in range(-k, k + 1):
            for dc in range(-k, k + 1):
                rr, cc = r0 + dr, c0 + dc
                if 0 <= rr < n and 0 <= cc < n and math.hypot(dr, dc) * self.res <= radius:
                    self.score[rr, cc] = 4
        self.engaged, self.path = False, []          # replan from the new map on the next step

    def _window(self, pose, goal):
        n = self.score.shape[0]
        xs, ys = (pose.x, goal[0]), (pose.y, goal[1])
        lo = self._cells(np.array([[min(xs) - self.window_margin, min(ys) - self.window_margin]]))
        hi = self._cells(np.array([[max(xs) + self.window_margin, max(ys) + self.window_margin]]))
        r0, c0 = max(int(lo[0][0]), 0), max(int(lo[1][0]), 0)
        r1, c1 = min(int(hi[0][0]) + 1, n), min(int(hi[1][0]) + 1, n)
        return r0, c0, r1, c1

    def _clearance(self, win):
        """Distance (m) from each cell to the nearest seen obstacle, or None if nothing seen."""
        r0, c0, r1, c1 = win
        occ = self.score[r0:r1, c0:c1] > 0
        if not occ.any():
            return None
        return distance_transform_edt(~occ) * self.res

    # ---------- planning ----------
    def _local(self, p, win):
        row, col = self._cells(np.array([p], float))
        r0, c0, r1, c1 = win
        return (min(max(int(row[0]) - r0, 0), r1 - r0 - 1), min(max(int(col[0]) - c0, 0), c1 - c0 - 1))

    def _world(self, cell, win):
        return (self.origin[0] + (cell[1] + win[1] + 0.5) * self.res,
                self.origin[1] + (cell[0] + win[0] + 0.5) * self.res)

    @staticmethod
    def _line_free(blocked, a, b):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) * 2 + 2
        rs = np.rint(np.linspace(a[0], b[0], n)).astype(int)
        cs = np.rint(np.linspace(a[1], b[1], n)).astype(int)
        return not blocked[rs, cs].any()

    @staticmethod
    def _free_near(blocked, cell, max_r=8):
        """The robot's own cell can be 'blocked' when it is close to a wall: start from the nearest
        free cell instead (within max_r cells)."""
        if not blocked[cell]:
            return cell
        r0, c0 = max(cell[0] - max_r, 0), max(cell[1] - max_r, 0)
        sub = blocked[r0:cell[0] + max_r + 1, c0:cell[1] + max_r + 1]
        free = np.argwhere(~sub)
        if not len(free):
            return None
        d = np.hypot(free[:, 0] + r0 - cell[0], free[:, 1] + c0 - cell[1])
        f = free[d.argmin()]
        return (int(f[0] + r0), int(f[1] + c0))

    def _search(self, blocked, win, pose, goal):
        s = self._free_near(blocked, self._local((pose.x, pose.y), win))
        g = self._free_near(blocked, self._local(goal, win))
        if s is None or g is None:
            return None, math.inf
        cells, cost, _ = grid_search(blocked, s, g, 1.0)
        self.plans += 1
        return cells, cost

    def _plan(self, clear, blocked, win, pose, goal):
        tight, t_cost = self._search(blocked, win, pose, goal)
        if not tight:
            return []
        roomy, r_cost = self._search(clear < self.radius + self.comfort_margin, win, pose, goal)
        cells = roomy if roomy and r_cost <= self.comfort_detour * t_cost else tight
        return [self._world(c, win) for c in cells]

    # ---------- per step ----------
    def update(self, reading, pose, goal):
        """Integrate the scan; return the point the policy should drive to (the real goal when the
        direct way is open or no route is known)."""
        if reading is None or pose is None:
            return goal
        if self.score is None:
            self._start(pose, goal)
        self._integrate(reading, pose)
        self.steps += 1
        win = self._window(pose, goal)
        clear = self._clearance(win)
        if clear is None:
            self.engaged, self.path, self.waypoint = False, [], None
            return goal
        blocked = clear < self.radius + self.margin
        here = self._free_near(blocked, self._local((pose.x, pose.y), win))
        direct = here is not None and self._line_free(blocked, here, self._local(goal, win))
        if direct:
            self.free_checks += 1
            if not self.engaged or self.free_checks >= self.release_checks:
                self.engaged, self.path, self.waypoint = False, [], None
                return goal
        else:
            self.free_checks = 0
        if not self.engaged or self.steps % self.replan_every == 0 or not self._path_ok(blocked, win):
            self.path = self._plan(clear, blocked, win, pose, goal)
            self.engaged = bool(self.path)
        if not self.engaged:
            return goal
        return self._subgoal(blocked, win, pose, goal)

    def _path_ok(self, blocked, win):
        return bool(self.path) and not any(blocked[self._local(p, win)] for p in self.path[::4])

    def _subgoal(self, blocked, win, pose, goal):
        pts = np.asarray(self.path)
        d = np.hypot(pts[:, 0] - pose.x, pts[:, 1] - pose.y)
        i0 = int(d.argmin())                                  # where on the route the robot is
        here = self._free_near(blocked, self._local((pose.x, pose.y), win))
        j = i0
        for k in range(i0, len(pts)):                         # farthest visible point within lookahead
            if np.hypot(pts[k, 0] - pose.x, pts[k, 1] - pose.y) > self.lookahead:
                break
            if here is None or self._line_free(blocked, here, self._local(pts[k], win)):
                j = k
        wx, wy = pts[j]
        seg = np.hypot(np.diff(pts[j:, 0]), np.diff(pts[j:, 1])).sum() if j < len(pts) - 1 else 0.0
        remaining = math.hypot(wx - pose.x, wy - pose.y) + seg + math.hypot(goal[0] - pts[-1, 0], goal[1] - pts[-1, 1])
        self.waypoint = (float(wx), float(wy))
        # a point in the waypoint's direction at the remaining route distance: the policy sees the
        # bearing of the route and how far it still has to go
        b = math.atan2(wy - pose.y, wx - pose.x)
        return (pose.x + remaining * math.cos(b), pose.y + remaining * math.sin(b))


def route_state(route, enabled):
    """For the UI: whether the guide is on, whether it is steering right now, and its route."""
    on = route is not None and route.engaged
    return {"enabled": bool(enabled), "engaged": bool(on),
            "path": [[round(x, 3), round(y, 3)] for x, y in route.path[::3]] if on else [],
            "waypoint": [round(v, 3) for v in route.waypoint] if on and route.waypoint else None}
