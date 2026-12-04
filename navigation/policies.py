"""Policies all share one interface:  act(observation, pose, goal) -> action index.

Learned policies (DQN, Q-learning) use only the observation (local sensors +
goal direction). The planner-follower uses the pose and a precomputed global
path, i.e. it assumes a known map.
"""
import math

from sensors.processing import wrap_angle


class Policy:
    name = "policy"

    def reset(self, **context):
        """Called at the start of every episode."""

    def act(self, observation, pose, goal):
        raise NotImplementedError


class DQNPolicy(Policy):
    """Greedy DQN. If the agent was trained with observation memory (frame stack / progress
    features), each policy instance keeps its own memory, cleared at every episode start."""
    name = "DQN"

    def __init__(self, agent):
        self.agent = agent
        self.memory = None
        self.reset()

    def reset(self, **context):
        factory = getattr(self.agent, "memory_factory", None)
        self.memory = factory() if factory else None
        self.last_input = None

    def net_input(self, observation):
        """What the network sees for `observation` right now (without recording it)."""
        return self.memory.preview(observation) if self.memory else observation

    def observe(self, observation):
        """Record an observation that another layer acted on (e.g. recovery), keeping memory in sync."""
        if self.memory:
            self.last_input = self.memory.push(observation)

    def act(self, observation, pose, goal):
        x = self.memory.push(observation) if self.memory else observation
        self.last_input = x
        return self.agent.act(x, epsilon=0.0)


class QTablePolicy(Policy):
    name = "Q-learning"

    def __init__(self, agent):
        self.agent = agent

    def act(self, observation, pose, goal):
        return self.agent.act(observation, epsilon=0.0)


def _dqn_inside(policy):
    p = policy
    while p is not None and not hasattr(p, "net_input"):
        p = getattr(p, "inner", None)
    return p


def network_input(policy, observation, decided=False):
    """The input the DQN inside `policy` (possibly wrapped) sees for `observation`.
    decided=True: the input of the decision just taken (after act), else a preview."""
    p = _dqn_inside(policy)
    if p is None:
        return observation
    if decided and getattr(p, "last_input", None) is not None:
        return p.last_input
    return p.net_input(observation)


class RecoveryWrapper(Policy):
    """Navigation-layer recovery behaviour around any reactive policy.

    A memoryless policy can get trapped in a fixed point (e.g. 'stop' forever
    or turning back and forth in place). If the robot has moved less than
    `min_progress` metres during the last `window` steps, it performs
    `duration` randomised escape actions: random turns, and forward only when
    the observation shows free space ahead. Comparable to the recovery
    behaviours of classical navigation stacks (e.g. ROS 2 Nav2).
    """

    ESCAPES = ("random", "open_space")

    def __init__(self, inner, action_space, beam_angles, max_range, window=12, min_progress=0.05,
                 duration=8, front_clearance=0.45, seed=0, escape="random", escape_distance=0.4,
                 max_escape_steps=30, align_tolerance=0.17):
        import numpy as np
        if escape not in self.ESCAPES:
            raise ValueError(f"escape must be one of {self.ESCAPES}")
        self.inner = inner
        self.name = f"{inner.name} + recovery"
        self.fwd = action_space.index_of("forward")
        self.turns = [action_space.index_of("turn_left"), action_space.index_of("turn_right")]
        self.angles = np.asarray(beam_angles, dtype=float)
        self.front = np.abs(self.angles) <= np.deg2rad(40)
        self.n_beams = len(beam_angles)
        self.max_range = max_range
        self.window, self.min_progress, self.duration = window, min_progress, duration
        self.front_clearance = front_clearance
        # escape = "random": original behaviour (random turns, forward only if the front is clear).
        # escape = "open_space": turn toward the most open direction in the scan and drive out
        # (escape_distance metres, or until blocked twice there, then the next most open direction).
        self.escape = escape
        self.escape_distance, self.max_escape_steps, self.align_tolerance = escape_distance, max_escape_steps, align_tolerance
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.recoveries = 0

    def reset(self, **context):
        import numpy as np
        self.inner.reset(**context)
        self.rng = np.random.default_rng(self.seed)   # reproducible per episode
        self.history = []
        self.remaining = 0
        self.last_source = "policy"
        self.turn_dir = self.turns[0]
        self.target = None            # open_space escape: absolute heading being escaped along
        self.excluded = []
        self.escape_from = None
        self.escape_steps = 0
        self.blocked = 0
        self.prev = None

    def _pick_direction(self, observation, pose):
        """Absolute heading of the most open beam, avoiding directions already found blocked."""
        import numpy as np
        rng_m = np.nan_to_num(np.asarray(observation[: self.n_beams], dtype=float), nan=1.0) * self.max_range
        absolute = pose.theta + self.angles
        score = rng_m - 0.05 * np.abs(self.angles)               # ties -> the one needing least turning
        for ex in self.excluded:
            score[np.abs(np.angle(np.exp(1j * (absolute - ex)))) < np.deg2rad(25)] = -np.inf
        return float(absolute[int(np.argmax(score))])

    def _open_space_act(self, observation, pose):
        moved = math.hypot(pose.x - self.escape_from[0], pose.y - self.escape_from[1])
        if moved >= self.escape_distance or self.escape_steps >= self.max_escape_steps:
            self.target = None
            return None
        self.escape_steps += 1
        rel = wrap_angle(self.target - pose.theta)
        if abs(rel) > self.align_tolerance:
            self.prev = None
            return self.turns[0] if rel > 0 else self.turns[1]
        if self.prev is not None and math.hypot(pose.x - self.prev[0], pose.y - self.prev[1]) < 0.01:
            self.blocked += 1                                     # forward was vetoed (e.g. by the shield)
            if self.blocked >= 2:
                self.excluded.append(self.target)
                self.target = self._pick_direction(observation, pose)
                self.blocked = 0
                self.prev = None
                rel = wrap_angle(self.target - pose.theta)
                if abs(rel) > self.align_tolerance:
                    return self.turns[0] if rel > 0 else self.turns[1]
        self.prev = (pose.x, pose.y)
        return self.fwd

    def act(self, observation, pose, goal):
        if self.target is not None:                               # open-space escape in progress
            a = self._open_space_act(observation, pose)
            if a is not None:
                self.last_source = "recovery"
                if hasattr(self.inner, "observe"):
                    self.inner.observe(observation)
                return a
            self.history = []
        self.history = (self.history + [(pose.x, pose.y)])[-self.window:]
        if self.remaining == 0 and len(self.history) == self.window:
            x0, y0 = self.history[0]
            if max(math.hypot(x - x0, y - y0) for x, y in self.history) < self.min_progress:
                self.recoveries += 1
                self.history = []
                if self.escape == "open_space":
                    self.excluded, self.blocked, self.prev, self.escape_steps = [], 0, None, 0
                    self.escape_from = (pose.x, pose.y)
                    self.target = self._pick_direction(observation, pose)
                    a = self._open_space_act(observation, pose)
                    self.last_source = "recovery"
                    if hasattr(self.inner, "observe"):
                        self.inner.observe(observation)
                    return a
                self.remaining = self.duration
                self.turn_dir = self.turns[int(self.rng.integers(2))]
        if self.remaining > 0:
            self.remaining -= 1
            self.last_source = "recovery"        # read by decision explanations
            if hasattr(self.inner, "observe"):
                self.inner.observe(observation)  # keep the network's memory in sync
            front = observation[: self.n_beams][self.front].min() * self.max_range
            if front > self.front_clearance and self.rng.random() < 0.6:
                return self.fwd
            return self.turn_dir
        self.last_source = "policy"
        return self.inner.act(observation, pose, goal)


def path_follower(action_space, name):
    """Path follower matching the robot's action set (holonomic robots translate toward waypoints)."""
    if "strafe_left" in action_space.names:
        return HolonomicPathFollowerPolicy(action_space, name)
    return PathFollowerPolicy(action_space, name)


class PathFollowerPolicy(Policy):
    """Follows a waypoint path using the same discrete action set as the RL agent:
    rotate toward a look-ahead point, then drive forward."""

    def __init__(self, action_space, name, lookahead=0.2, heading_tolerance=0.15, spacing=0.05):
        self.name = name
        self.fwd = action_space.index_of("forward")
        self.left = action_space.index_of("turn_left")
        self.right = action_space.index_of("turn_right")
        self.stop = action_space.index_of("stop")
        self.lookahead = lookahead
        self.tol = heading_tolerance
        self.spacing = spacing
        self.path = []
        self.idx = 0

    def reset(self, path=None, **context):
        """Densify the waypoint path so the look-ahead point slides smoothly
        around corners instead of jumping to the next (distant) waypoint."""
        self.path, self.idx = [], 0
        path = list(path or [])
        for (x0, y0), (x1, y1) in zip(path, path[1:]):
            n = max(1, int(math.hypot(x1 - x0, y1 - y0) / self.spacing))
            self.path += [(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n) for k in range(n)]
        if path:
            self.path.append(path[-1])

    def act(self, observation, pose, goal):
        if not self.path:
            return self.stop
        # advance along the path to the first point beyond the look-ahead distance
        while self.idx < len(self.path) - 1 and \
                math.hypot(self.path[self.idx][0] - pose.x, self.path[self.idx][1] - pose.y) < self.lookahead:
            self.idx += 1
        tx, ty = self.path[self.idx]
        err = wrap_angle(math.atan2(ty - pose.y, tx - pose.x) - pose.theta)
        if err > self.tol:
            return self.left
        if err < -self.tol:
            return self.right
        return self.fwd


class HolonomicPathFollowerPolicy(PathFollowerPolicy):
    """Waypoint follower for omnidirectional robots: translates toward the look-ahead point
    along the closest of its translation directions (forward, diagonals, sideways). It
    rotates only as much as needed (< 22.5 deg, or more when the target is behind - there is
    no reverse action) to line one of those directions up with the path."""

    DIRS = {"forward": 0.0, "forward_left": math.pi / 4, "forward_right": -math.pi / 4,
            "strafe_left": math.pi / 2, "strafe_right": -math.pi / 2}

    def __init__(self, action_space, name, **kw):
        super().__init__(action_space, name, **kw)
        self.dirs = [(action_space.index_of(n), a) for n, a in self.DIRS.items() if n in action_space.names]

    def act(self, observation, pose, goal):
        if not self.path:
            return self.stop
        while self.idx < len(self.path) - 1 and                 math.hypot(self.path[self.idx][0] - pose.x, self.path[self.idx][1] - pose.y) < self.lookahead:
            self.idx += 1
        tx, ty = self.path[self.idx]
        err = wrap_angle(math.atan2(ty - pose.y, tx - pose.x) - pose.theta)
        idx, d = min(self.dirs, key=lambda d: abs(wrap_angle(err - d[1])))
        resid = wrap_angle(err - d)
        # The translation directions are 45 deg apart. Translating up to 22.5 deg off the path
        # drifts toward obstacles (and the safety layer then blocks it indefinitely), so first
        # rotate until one direction lines up with the path, within the same tolerance the
        # differential-drive follower uses for its heading.
        if resid > self.tol:
            return self.left
        if resid < -self.tol:
            return self.right
        return idx
