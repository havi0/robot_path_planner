"""NavigationCore: the single sense -> decide -> (safety) -> act step used by BOTH
the Gymnasium training environment and the deployment controller. Because
training and deployment share this code path, the observation and action
definitions cannot drift apart between simulation and hardware."""
import math
from dataclasses import dataclass

from navigation.actions import STOP


@dataclass
class StepResult:
    observation: object       # np.ndarray, or None if sensors/pose unavailable
    requested: object         # VelocityCommand chosen by the policy
    executed: object          # VelocityCommand actually sent (after safety)
    safety: object            # SafetyDecision or None
    reading: object
    pose: object
    distance_to_goal: float
    reached: bool
    collided: bool
    bumped: object = None     # bumper contact this step ({"x","y","angle",...}) or None
    maneuver: bool = False    # a bump reaction drove this step, not the policy


class NavigationCore:
    def __init__(self, backend, obs_builder, action_space, control_dt, goal_radius, safety=None):
        self.backend = backend
        self.obs_builder = obs_builder
        self.actions = action_space
        self.control_dt = control_dt
        self.goal_radius = goal_radius
        self.safety = safety
        self.route = None         # optional navigation.route_guide.RouteGuide (long way round)
        self.bumper = None        # optional navigation.bumper.BumpReaction (back off + turn after a bump)
        self.goal = None
        self.last_cmd = STOP
        self.last_reading = None
        self.last_pose = None
        self.path_length = 0.0

    def begin(self, goal):
        self.goal = goal
        self.last_cmd = STOP
        self.path_length = 0.0
        if self.safety:
            self.safety.reset_motion_state()
        if hasattr(self.obs_builder, "reset"):
            self.obs_builder.reset()
        if self.route is not None:
            self.route.reset()
        if self.bumper is not None:
            self.bumper.reset()
        self.last_pose = self.backend.get_pose()
        self.last_reading = self.backend.read_sensors()
        return self._observe(self.last_reading, self.last_pose)

    def distance_to_goal(self, pose):
        return math.hypot(self.goal[0] - pose.x, self.goal[1] - pose.y)

    def step(self, action):
        maneuver = self.bumper is not None and self.bumper.active
        requested = self.bumper.next_command() if maneuver else self.actions.to_command(action)
        kw = {"maneuver": True} if maneuver else {}      # only bump reactions may reverse
        decision = None
        cmd = requested
        n = int(self.safety.cfg.get("substeps", 1) or 1) if self.safety else 1
        if n <= 1:
            if self.safety:
                decision = self.safety.filter(requested, self.last_reading, self.backend.now(),
                                              self.backend.is_connected(), self.control_dt, **kw)
                cmd = decision.command
            self.backend.send_command(cmd)
            self.backend.wait(self.control_dt)
            reading = self.backend.read_sensors()
        else:
            # safety.substeps > 1: the policy still decides once per control period, but the shield
            # re-checks the held command on a fresh scan n times per period (e.g. at the LiDAR's own
            # scan rate), so movers are confirmed and evaded sooner. Training never uses the shield.
            h = self.control_dt / n
            reading, reasons = self.last_reading, []
            for i in range(n):
                decision = self.safety.filter(requested, reading, self.backend.now(), self.backend.is_connected(), h, **kw)
                cmd = decision.command
                reasons += [r for r in decision.reasons if r not in reasons]
                self.backend.send_command(cmd)
                self.backend.wait(h)
                reading = self.backend.read_sensors()
                if self.backend.collision_detected() or getattr(self.backend, "bump_info", None):
                    break
            decision = type(decision)(cmd, requested, reasons)

        bump = self.backend.take_bump() if self.bumper is not None else None
        if bump is not None:
            mark = self.bumper.trigger(bump, reading)
            if self.route is not None:
                self.route.mark_obstacle(bump["x"], bump["y"], mark)
        pose = self.backend.get_pose()
        if pose is not None and self.last_pose is not None:
            self.path_length += math.hypot(pose.x - self.last_pose.x, pose.y - self.last_pose.y)
        self.last_cmd = cmd
        self.last_pose, self.last_reading = pose, reading

        dist = self.distance_to_goal(pose) if pose is not None else float("inf")
        return StepResult(
            observation=self._observe(reading, pose),
            requested=requested, executed=cmd, safety=decision, reading=reading, pose=pose,
            distance_to_goal=dist, reached=dist <= self.goal_radius,
            collided=self.backend.collision_detected(), bumped=bump, maneuver=maneuver,
        )

    def _observe(self, reading, pose):
        if reading is None or pose is None:
            return None
        # with a route guide, the policy drives toward a point on the planned route while the direct
        # way is blocked; success is still measured against the real goal
        target = self.route.update(reading, pose, self.goal) if self.route is not None else self.goal
        return self.obs_builder.build(reading, pose, target, self.last_cmd)
