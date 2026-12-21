# Safety tuning: policy alone under 5 % collisions (2026-12-21)

Goal (Phase 1 SMART target): policy alone (no shield, no recovery) at most 5 % collisions on the
benchmark, measured by the 95 % Wilson upper bound.

Most remaining collisions of the best ablation configuration (`full-sectormin`) were the robot clipping an
obstacle beside it. Three changes were tried, 5 training seeds x 250k steps each, same benchmark and
protocol as `results/ablation.md` (45 unseen scenarios x 2 = 90 episodes per seed).

`ABLATION_ROOT=D:/rl-ablation python -m evaluation.safety_tuning run|report`

| Configuration | Change | Seeds | Success | Collision [95 % CI] | + shield: success / collision |
|---|---|---|---|---|---|
| full-sectormin (previous best) | - | 5 | 88.4 % | 6.9 % [4.9-9.6] | 79.6 % / 1.1 % |
| safe-select | checkpoint chosen with collision weight 4 | 5 | 87.6 % | 6.7 % [4.7-9.4] | 73.8 % / 1.3 % |
| safe-reward | + proximity penalty -0.2 within 0.40 m | 10 | 86.8 % | 5.4 % [4.1-7.1] | 81.0 % / 1.2 % |
| **safe-reward2** | + proximity penalty -0.3 within 0.45 m | 5 | **84.9 %** | **2.9 % [1.7-4.9]** | 76.4 % / 1.3 % |

`safe-reward2` meets the target on the benchmark, including the upper bound (4.9 %). Success per seed
varies widely (69-99 %).

## Confirmation on fresh maps

Three configurations were compared on the same benchmark, so picking the best one could flatter it.
`python -m evaluation.safety_confirm` re-tests the previous best and `safe-reward2` (all 5 seeds each) on
maps no model or decision has seen: nine map types x 12 fresh maps, policy alone, sensor noise 0.02 m,
motion noise 0.05 (540 episodes per configuration).

| Configuration | Success [95 % CI] | Collision [95 % CI] |
|---|---|---|
| full-sectormin | 79.8 % [76.2-83.0] | 12.0 % [9.6-15.1] |
| **safe-reward2** | 79.8 % [76.2-83.0] | **5.9 % [4.2-8.2]** |

On fresh maps the stronger clearance penalty halves collisions with no loss of success; the intervals do
not overlap. These maps are harder than the benchmark for both models, so the absolute rate (5.9 %) is
above 5 %. Most remaining collisions are with moving obstacles (18 of 32), which the policy alone cannot
see coming; the predictive shield handles those in deployment.

The deployed model (`models/dqn.pt`) is unchanged; the route guide, moving-obstacle and bumper results
still use it.
