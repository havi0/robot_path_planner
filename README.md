# Sim-to-Real Autonomous Robot Path Planning and Obstacle Avoidance Using Deep Reinforcement Learning

A differential-drive robot learns to reach a goal while avoiding obstacles using
a Deep Q-Network trained entirely in a 2D simulation. The navigation stack is
built around a hardware abstraction layer and an independent safety layer, so
the same policy and code path can later drive a physical robot (ROS 2) —
**but no hardware is required**: training, evaluation, visualisation and
safety validation all run on an ordinary computer.

* Methodology, experiments, results and limitations: [REPORT.md](REPORT.md)
* Architecture and interfaces: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
* Hardware integration + safety procedure: [docs/HARDWARE.md](docs/HARDWARE.md)
* Web studio architecture, API and dev setup: [docs/STUDIO.md](docs/STUDIO.md)
* Collision & navigation reliability fix (root causes, measurements): [docs/COLLISION_FIX.md](docs/COLLISION_FIX.md)
* Robot selection (catalog, kinematics, policy compatibility): [docs/ROBOTS.md](docs/ROBOTS.md)
* Decision explanations ("Why this action?"): [docs/EXPLANATIONS.md](docs/EXPLANATIONS.md)
* NEXUS 2.0 research features (copilot, scenarios, counterfactuals, risk, designer, registry): [docs/NEXUS2.md](docs/NEXUS2.md)
* Raw experiment output: [results/RESULTS.md](results/RESULTS.md), [results/safety_validation.md](results/safety_validation.md)

## NEXUS studio (web application)

A premium web interface for the whole project: live simulation, Training Lab,
experiments, algorithm comparison, analytics and the hardware bridge — plus
NEXUS 2.0 research tools: scenario generator & curriculum, map analyzer,
behaviour profiler, exact counterfactuals, risk explorer, experiment designer,
model registry and a grounded Research Copilot. All backed by the real Python stack. Details: [docs/STUDIO.md](docs/STUDIO.md).

```bash
cd studio && npm install && npm run build && cd ..   # one-time frontend build
python main.py studio                                 # open http://127.0.0.1:8000
```

## Desktop app (Windows)

Run once to create **NEXUS Robotics Studio** shortcuts on the Desktop and in the Start Menu:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_app.ps1
```

The shortcut runs `app/nexus_app.pyw`: it starts the backend silently (if it is not already
running), opens the studio in its own app window (Edge/Chrome app mode, no address bar), and
stops the backend when the window is closed. Logs: `data/logs/app_launcher.log`, `data/logs/app_server.log`.
Uninstall: delete the two shortcuts.

## Install

```bash
pip install -r requirements.txt
```
Python 3.10+; CPU is enough (DQN training takes ~10 minutes).

## Quick start

```bash
python main.py demo                      # interactive simulator (uses models/dqn.pt)
python main.py evaluate --episodes 100   # DQN vs Q-learning vs A* vs Dijkstra on unseen maps
python main.py safety-test               # safety validation with fault injection
python -m pytest tests                   # unit tests
```

### Train
```bash
python main.py train-dqn                 # -> runs/dqn_<time>/, best model copied to models/dqn.pt
python main.py train-qlearning           # -> models/qlearning.pt
python main.py --set training.total_steps=100000 --set world.obstacle_density=0.2 train-dqn
```

### Experiments (all numbers in the report come from here)
```bash
python main.py experiments --dqn-run runs/<dqn run> --q-run runs/<q-learning run>
```
Writes CSVs, figures and `results/RESULTS.md`: method comparison, obstacle-density
sweep, generalisation to out-of-distribution maps, sensor/motion-noise sweeps,
moving obstacles.

### Validation, ablation and robustness studies
```bash
python main.py validate --model models/dqn.pt        # policy alone vs the 90-episode benchmark target
python main.py find-failures --model models/dqn.pt   # search unseen maps for failures -> hard training pool
python main.py train-dqn --init-from models/dqn.pt --hard-pool <pool.json>   # fine-tune on the failures
python -m evaluation.ablation run --workers 9        # leave-one-out ablation, 5 seeds (resumable)
python -m evaluation.ablation report                 # -> results/ablation.md
python -m evaluation.robot_matrix                    # 5 robots x 5 controllers -> results/robot_matrix.md
python -m evaluation.dynamic_benchmark               # moving obstacles, shield variants -> results/dynamic_benchmark.md
```
Optional training extensions (all off by default, see `config/default.yaml`): dueling
heads, prioritised replay, n-step returns, observation memory (frame stack + progress
features), command-latency and motor-lag randomisation, a 9-type scenario mix,
sector-minimum LiDAR beams and collision-weighted checkpoint selection.

### Simulator controls (`python main.py demo`)
| Key / button | Action |
|---|---|
| SPACE / *Start / Pause* | start, pause, resume |
| R / *Reset map*, N / *Next map* | restart episode / new unseen map |
| M / *Mode* | switch EVALUATE ⇄ TRAIN (live DQN training) |
| P / *Policy* | DQN, Q-learning, A*, Dijkstra |
| S / *Shield* | safety layer on/off |
| X | emergency stop (latched) |
| UP / DOWN | obstacle density |
| O, G | moving obstacles, obstacle shapes (normal / clutter / walls) |
| L, + / − | LiDAR beams, simulation speed |
| mouse click | move the goal |

### Robot-side tools (work with the simulator; `--backend wifi` or `ros2` for hardware)
```bash
python main.py monitor --drive           # monitor + teleop (arrows), D = autonomous, SPACE = e-stop
python main.py calibrate                 # motion calibration (sim verifies against hidden ground truth)
python main.py deploy --backend sim      # run the policy through the full deployment path
python main.py deploy --predictive       # ... with the moving-obstacle (predictive) shield
python main.py virtual-robot             # software stand-in for the ESP32 robot (Wi-Fi protocol)
python main.py deploy --backend wifi --robot-ip 127.0.0.1 --goal 1.5 0   # drive it
python main.py deploy --backend wifi --arena arenas/example-3x3.yaml --goal-index 0   # logged real trial
python main.py arena-sim --arena arenas/example-3x3.yaml   # simulated twin of the arena trials
python main.py sim-vs-real --arena-name example-3x3       # compare real trial log with the twin
```
Hardware: ESP32 + YDLIDAR X2 + TB6612 two-wheel robot, firmware in `firmware/esp32_robot/`
(PlatformIO). Build steps: `docs/BUILD_GUIDE.md`; link protocol: `docs/WIFI_PROTOCOL.md`.

## How it works (short)

* **Robot:** circular differential drive (r = 0.15 m), unicycle kinematics,
  4 discrete actions: forward 0.3 m/s, turn left/right 1.2 rad/s in place, stop;
  one decision every 0.25 s.
* **Observation (29 values, robot frame):** 24 LiDAR ranges (360°, 3 m), goal
  distance, sin/cos of goal bearing, last linear/angular command.
* **Reward:** +10 goal, −40 collision, time penalty, progress toward goal,
  penalties for stopping, near-obstacle proximity and left/right dithering.
* **DQN:** 2×128 MLP, Double DQN, replay buffer, target network, ε-greedy.
* **Domain randomisation:** new random map per episode, density, wheel
  calibration error, motion noise, sensor noise and dropouts.
* **Baselines:** tabular Q-learning (same observations, discretised); A* and
  Dijkstra on the **known** map, executed by a path follower using the same actions.
* **Safety layer:** velocity/acceleration limits, latched e-stop, swept-corridor
  proximity stop, sensor timeout/fault, link loss, manual override, plus
  backend and firmware watchdogs. Optional predictive mode (`safety.predictive`,
  on in the studio, `deploy --predictive`) tracks moving obstacles in the scan,
  holds the robot back from predicted conflicts and evades (forward or slow
  reverse) when standing still would be hit.
* **Stuck recovery:** when no progress is made, turn toward the most open
  LiDAR direction and drive out before handing control back to the policy.
