# Route guide: taking the long way round (2026-12-04)

Problem: the DQN policy sees 24 beams and steers straight at the goal. At a gap it can see through but
cannot fit through (or a dead end / U-shape), it keeps trying and times out.

Fix (`navigation/route_guide.py`, no retraining): map what the LiDAR has seen, grow obstacles by the
robot radius + 3 cm so gaps narrower than the robot close, plan with A* (unseen space counts as free,
routes with more clearance preferred when at most 1.3x longer). While the straight line to the goal is
blocked on that map, the policy is shown a point ~0.8 m ahead on the route instead of the goal.
About 3 ms per step.

New map type `blocked_shortcut`: a wall with a 0.14-0.22 m gap on the direct line (robot is 0.30 m wide)
and a 0.6-0.8 m gap further along. Not part of benchmark-v1 or the training mix (those keep the
original nine types).

## Result (fresh maps, seeds 5,000,000+; `models/dqn.pt` + recovery + improved shield)

`python -m evaluation.route_study --maps 60`

| Map type | Success off | Success on | Collision off | Collision on |
|---|---|---|---|---|
| blocked_shortcut | 15% | **98%** | 0% | 0% |
| dead_end | 15% | **98%** | 0% | 0% |
| u_trap | 7% | **100%** | 0% | 0% |
| narrow_passage (passable) | 55% | **90%** | 0% | 0% |
| dense_field | 77% | 93% | 0% | 0% |
| all nine original types | 72% | **97%** | 1% | 0% |
| 1-3 moving obstacles (300 maps) | 85% | 92% | 5% | 3% |

## Notes

* The map is built in the odometry frame, so on hardware odometry drift will slowly blur it;
  episodes are short, so this should be minor, but check it in real trials.
* One failure seen while building it (a route through a slot only just wider than the robot) led to
  the "prefer clearance" rule; the table above uses maps not looked at before that change.
