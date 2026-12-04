# Moving obstacles: shield improvements (2026-12-04)

Milestone M2: ≤ 10% collisions with 1–3 moving obstacles. Benchmark protocol as in
`evaluation.dynamic_benchmark` (DQN + recovery, sensor noise 0.02 m, motion noise 0.05, movers 0.2 m/s
that do not avoid the robot), run on map sets that were **not** used for tuning or diagnosis.
Collision: 95% Wilson interval.

## Final result (never-used maps, seeds heldout + 20000 + 15000 + i, 60 maps × 1/2/3 movers)

| Model | Shield | Success | Collision |
|---|---|---|---|
| best ablation config (5 seeds, 900 episodes) | predictive, old evasion | 90.3% | 6.8% [5.3%–8.6%] |
| best ablation config (5 seeds, 900 episodes) | **predictive, new defaults** | **93.0%** | **3.1% [2.2%–4.5%]** |
| current `models/dqn.pt` (180 episodes) | predictive, old evasion | 86.1% | 11.1% [7.3%–16.5%] |
| current `models/dqn.pt` (180 episodes) | **predictive, new defaults** | **92.8%** | **3.9% [1.9%–7.8%]** |

Static benchmark with the shield on (no movers), best config, 450 episodes: success 96.4% → 94.9%,
collision 0.0% → 0.2% (1 episode). Original (non-predictive) shield at 8 Hz: unchanged (1.3% collisions).

## What changed (safety/safety_layer.py, navigation/core.py)

Diagnosis: with the old evasion, 95–98% of remaining collisions were a mover walking into a **stopped**
robot. Three causes, three fixes:

1. **Escapes were scored by one 0.25 s period** (≈7 cm of travel), so standing still almost always looked
   as good. `evasion_mode: sustained` scores each escape arc as if the robot keeps driving it, looks
   2.5 s ahead, checks the arc against static obstacles for 1 s (0.5 s / 0.25 s in tight spots), and
   keeps the escape under way unless another is clearly better (no forward/back dithering).
   Reverse escape speed 0.15 → 0.25 m/s.
2. **The shield ran once per 0.25 s**: movers were confirmed late and escapes corrected late.
   `substeps: 2` re-checks the held command on a fresh scan every 0.125 s (≈ the YDLIDAR X2 scan rate);
   the policy still decides every 0.25 s, so no retraining is needed.
3. For hardware: a LiDAR slower than the shield delivers the same scan twice. Repeats within
   `repeat_scan_s` (0.2 s) are skipped and their ego-motion carried over, so mover speeds are not halved;
   older identical scans (still robot, still room) still reach the tracker, so stale tracks cannot
   block the robot forever.

Effect of each step (best config, 5 seeds; maps used for diagnosis, so indicative only):

| Shield | Collision |
|---|---|
| old evasion | 6.6% |
| + sustained escape, reverse 0.25 m/s, tight-spot fallback | 4.4% |
| + commitment | 4.3% |
| + checks at 8 Hz | 1.9% (12 Hz: 2.4%) |

## What did not help (results/mover_study.md)

* Training with 0–3 extra (partly people-like) movers per episode: no clear change.
* Adding tracked mover position/velocity to the observation (`sensor.mover_slots=2`): moving-obstacle
  collisions slightly worse and static success 88% → 81%. Kept as an option, off by default.

## Caveats

* Benchmark movers never swerve; real people do, so real-world rates should be lower, but the
  hardware LiDAR rate and latency must be checked: substeps 2 assumes a scan roughly every 0.125 s.
* Settings were tuned on map sets 0–10000; the final table uses a separate, untouched set.
