# Low-cost hardware prototype — design

## Intent and why

The project-review judges liked the path-planner plan and asked for a **hardware prototype**: a real robot that drives
to a goal using the trained Double-DQN policy, protected by the existing safety shield. The team owns no robot parts
and wants to spend **as little money as possible**. A friend's laptop is available to act as the robot's "brain".

Success for the team: a small robot that, in a test arena, drives to a goal on its own with the policy deciding and the
shield protecting it, with recorded trial results the team can show the judges — following the roadmap on the review
deck (robot bring-up in January 2027, ≥ 20 real-robot trials in February 2027).

## Goals

1. A two-wheel differential-drive robot with a 360° LiDAR, wheel encoders and a physical e-stop, total parts cost
   about **₹8,000–12,000, typically ≈ ₹10,000** plus delivery (prices at 2026-12-01, Indian online sellers).
2. An ESP32 on the robot that streams the LiDAR scan and wheel odometry to the laptop over Wi-Fi and executes velocity
   commands from the laptop, with a firmware watchdog.
3. A new laptop-side `WifiBackend` that implements the existing `RobotBackend` interface, so the existing policy,
   `SafetyLayer`, `calibrate`, `monitor` and `deploy` commands run on the real robot unchanged, via `--backend wifi`.
4. Automated tests for the laptop side against a fake robot (no hardware needed), like the existing ROS 2 bridge tests.
5. A build guide: parts list with links, wiring diagram, assembly, firmware flashing, and the bring-up procedure.
6. A way to record per-trial results (outcome, time, path length, safety interventions, decision latency) for the
   February trials, and to run the same arena and goals in simulation for the deck's sim-vs-real comparison
   (February 2027 milestone M3: sim-to-real gap ≤ 15 points).

## Non-goals

- Running the policy **on the robot** (Raspberry Pi). Planned as a possible later stage; nothing here may block it
  (the ESP32, motors, LiDAR and chassis must be reusable if a Pi is added later).
- ROS 2 on the robot or the laptop for this prototype.
- Maps, SLAM, localisation beyond wheel odometry, moving-obstacle handling.
- NEXUS studio (web UI) support for the Wi-Fi robot. The CLI `monitor` window is the live view for now.
- Retraining the policy for this robot (may come later if trials show it is needed).

## Anti-goals (failure even if it "works")

- Any path where the robot can move without the safety layer, the laptop-side watchdog, the firmware watchdog **and**
  the physical e-stop all in place.
- A parts list that drifts much above ~₹12k without the team agreeing.
- A build that needs tools or skills a second-year student team cannot reasonably get (e.g. 3D printer required,
  SMD soldering). Basic soldering and screwdrivers are fine.

## Constraints from the existing project

- **Footprint:** the policy and shield assume a circular robot of radius **0.15 m** (`config/default.yaml: robot.radius`,
  `config/robot_profile.yaml: geometry.radius`). The chassis must fit inside a 30 cm circle; smaller is fine
  (conservative), and the profile radius stays 0.15 m.
- **Sensor layout:** the policy expects 24 beams over 360°, max range 3.0 m. The real scan is resampled with the
  existing `sensors.processing.resample_scan` (minimum range per sector; NaN where no valid return) and the profile's
  `sensor.scan_angle_offset_deg` so 0° = robot forward.
- **Actions:** forward 0.3 m/s, turn ±1.2 rad/s, stop; one decision every `control_dt` = 0.25 s (4 Hz). The robot
  must be able to reach 0.3 m/s and 1.2 rad/s, but first trials run with the profile limit at **0.1 m/s**
  (backend clamps, as `HardwareBackend` does).
- **Interface:** `backends/base.py: RobotBackend` — `connect`, `disconnect`, `is_connected`, `read_sensors`
  (→ `SensorReading` in the training layout, or None), `get_pose` (→ `Pose` from odometry), `send_command`
  (already safety-filtered), `stop`, `wait(dt)`, `now()`. Same clock for sensor timestamps and `now()`.
- **Watchdog values:** `watchdog.command_timeout` 0.5 s and `watchdog.odom_timeout` 0.5 s from the robot profile.
- The laptop is the friend's: setup must be a normal Python install of this repo (Windows, macOS or Linux), no WSL,
  no ROS.

## Approaches considered

| Approach | Cost | Trade-off |
|---|---|---|
| **A. Laptop as brain (chosen)** — ESP32 on the robot, policy on the laptop over Wi-Fi | ~₹8–12k | Cheapest real prototype. Decisions are not on the robot, so the deck's "≤ 10 ms on a Raspberry Pi 4" target is not tested yet; Wi-Fi adds latency (fine at 4 Hz). |
| B. Raspberry Pi on the robot, ROS 2 + existing `HardwareBackend` | ~₹17–18k | Fully self-contained, tests the Pi latency target, but ~₹6–7k more and more setup; still needs a microcontroller for motors. |
| C. A now, add a Pi later | A now, +₹6–7k later | What A is designed to allow; not a separate build now. |

Dropped: buying a TurtleBot3 (cost), ultrasonic sensors instead of LiDAR (policy trained on 360° scans — would need
retraining), salvaged robot-vacuum LiDAR (unpredictable models/prices).
The team picked **A** ("my friend can use his laptop").

## Design

### Hardware (parts list — prices are indicative, check before ordering)

| Part | Choice | Approx. ₹ |
|---|---|---|
| LiDAR | YDLIDAR X2 / X2L (360°, 8 m, UART) | 4,900–6,300 |
| Controller | ESP32 dev board (e.g. ESP32-DevKitC / WROOM-32) | ~400 |
| Motors | 2 × JGA25-370 12 V geared DC motor **with Hall encoder**, ~130–200 rpm | 600–1,500 |
| Wheels | 2 × 65 mm wheels matching the motor shaft, + 1 ball caster | ~300 |
| Motor driver | dual H-bridge rated for the motors' stall current (TB6612FNG if stall ≤ ~1.2 A per motor; otherwise a higher-current driver) | 150–400 |
| Power | 3 × 18650 Li-ion (3S) + holder + 3S BMS + charger; buck converter 12 V → 5 V (≥ 2 A) for ESP32 and LiDAR | 1,000–1,600 |
| Chassis | round acrylic/plywood plate(s) ≤ 30 cm diameter, standoffs, motor brackets | 300–600 |
| Safety | latching mushroom e-stop switch in the **motor power line** | 150–300 |
| Misc | wires, connectors, fuse, switch, capacitors, zip ties | ~300 |

Wheel speed check: 0.3 m/s on 65 mm wheels ≈ 88 rpm at the wheel, so a 130–200 rpm motor gives headroom.

**Electrical rules:** common ground; motor power passes through the fuse and the e-stop; the 5 V rail feeds ESP32 and
LiDAR only; LiDAR UART TX → ESP32 RX (check logic level; add a divider if the LiDAR outputs 5 V); encoder channels on
interrupt-capable ESP32 pins; battery voltage read on an ADC pin through a divider.

### Robot firmware (ESP32, Arduino framework via PlatformIO, in `firmware/esp32_robot/`)

- Creates its own Wi-Fi access point (fixed SSID/password in a config header; robot IP 192.168.4.1), so it works
  without college Wi-Fi. The laptop joins this network.
- Reads LiDAR packets continuously and keeps the latest full revolution as **360 one-degree bins** (minimum range in mm,
  0 = no return).
- Counts encoder ticks; runs a per-wheel PI speed loop; integrates odometry (x, y, yaw) on the ESP32.
- Receives commands (v m/s, ω rad/s) and converts them to wheel speeds with the profile's wheel base and wheel radius
  (sent from the laptop at connect, so they live in one place: `robot_profile.yaml`).
- **Firmware watchdog:** no valid command for 0.5 s → motors stop and a `watchdog_tripped` flag is set until the next
  valid command.
- Sends telemetry at 10 Hz: protocol magic + version, sequence number, robot timestamp (ms), 360-bin scan with the
  scan's completion timestamp, odometry pose, flags (e-stop pressed, watchdog tripped, LiDAR fault), battery voltage.

### Wire protocol (UDP)

Fixed-layout little-endian binary packets with a magic number, protocol version and sequence number; the exact layout
is specified once in `docs/WIFI_PROTOCOL.md` and mirrored by the firmware header and the Python codec. Two message
types: `TELEMETRY` (robot → laptop) and `COMMAND` (laptop → robot: seq, v, ω). A `HELLO` (laptop → robot) carries the
wheel base, wheel radius and speed limits. Packets with wrong magic/version/size are dropped and counted.

### Laptop side

- `backends/wifi_protocol.py`: encode/decode for the three message types (pure Python, no hardware).
- `backends/wifi_backend.py`: `WifiBackend(RobotBackend)`, `name = "wifi"`.
  - `connect()`: open the UDP socket, send `HELLO`, start a receiver thread.
  - `read_sensors()`: latest scan → `resample_scan` to the 24-beam training layout with `scan_angle_offset_deg` and
    `min_valid_range` → `SensorReading` with the laptop-side receive time as timestamp; None before the first scan.
  - `get_pose()`: latest odometry → `Pose`.
  - `is_connected()`: telemetry younger than `watchdog.odom_timeout`.
  - `send_command()`: clamp to profile limits, apply calibration scales (same as `HardwareBackend`), send `COMMAND`;
    a keep-alive thread resends the last command at 10 Hz so the firmware watchdog only trips on real link loss.
  - The keep-alive stops resending once no new command has come from the control loop for `watchdog.command_timeout`,
    so a frozen laptop program still trips the firmware watchdog.
  - `stop()`: send zero command 3×. `wait(dt)`: sleep to hold the control rate. `now()`: `time.monotonic()`.
  - Surfaces robot flags (e-stop, watchdog, LiDAR fault, battery) for the monitor window.
- `config/robot_profile.yaml`: new `wifi:` section (robot IP, ports) plus the real wheel base/radius.
- `main.py`: `--backend` accepts `wifi` for `calibrate`, `monitor` and `deploy`.
- Trial recording: each `deploy` run appends one row to `results/real_trials.csv`: time, arena, goal, speed stage,
  operator-confirmed outcome, measured final position, odometry final position and error, duration, odometry path
  length, safety interventions by reason, inference time and full-loop latency (mean/max). See the sections below.

### Speed stages (our call)

The policy was trained at forward 0.3 m/s and turns of ±1.2 rad/s (only ±10 % variation), so results recorded at a
lower speed would not show how the trained policy really performs. The robot therefore climbs through three stages,
each set by the profile's `limits` (the angular limit scales with the linear one):

| Stage | Linear limit | Angular limit | Gate to move on |
|---|---|---|---|
| 1. Bench and first floor runs | 0.1 m/s | 0.5 rad/s | bench test passes; 5 floor runs with no contact |
| 2. Intermediate | 0.2 m/s | 0.9 rad/s | 5 arena runs with no contact and no e-stop needed |
| 3. Recorded trials | 0.3 m/s | 1.2 rad/s | the ≥ 20 recorded February trials run here |

**Calibration fix:** `navigation/calibration.py` currently always commands `cfg.actions.forward` (0.3 m/s) and
computes the expected distance from 0.3. With a lower limit the backend clamps the command, so calibration reports a
wrong scale (≈ 0.33 at 0.1 m/s), and `send_command` then divides by it, which sends ≈ 0.3 m/s to the motors. Calibration
must command, and compute the expected distance and angle from, the speed actually sent after clamping. As a second
line of defence, the firmware clamps wheel speeds to the HELLO limits **after** all scaling.

### Trial outcomes (our call: no bumper, to keep cost down)

The robot has no contact sensor, so `collision_detected()` stays False and odometry drifts. After each `deploy` run
the operator confirms the outcome: **success**, **contact** (the robot touched an obstacle), **e-stop** (operator
pressed it) or **timeout**; then enters the robot's final position measured on the floor with a tape measure (floor
markings). A pressed e-stop (from the telemetry flag) pre-fills the outcome as **e-stop**. Success is judged on the
measured position, not odometry; the odometry end position and its error are also logged.

### Decision latency (our call: measure the whole loop)

Inference time alone (`policy.act()`, ≈ 0.1 ms on a laptop) says almost nothing. The log records the **full loop**:
LiDAR revolution completed on the robot → command applied to the motors on the robot, Wi-Fi included. For this the
protocol carries:
- in `COMMAND`: the sequence number of the telemetry packet the decision was based on;
- in `TELEMETRY`: the sequence number and robot time at which the latest command was applied;
- a clock-offset estimate between laptop and robot from round trips at `HELLO` time.

The log keeps both inference time and full-loop latency (mean and maximum per run).

### Trial arena and the sim-vs-real comparison

The deck's February 2027 milestone (M3) requires a **sim-to-real gap ≤ 15 points**, so this comparison is in scope:
- A test arena is described once in a small YAML file (walls, box obstacles, start pose, list of goals), measured from
  the real floor setup.
- A tool builds the same arena as a simulation `World` and runs the same goals there with the same policy and
  shield, so both sets of results go into one comparison table (success rate with 95 % Wilson bounds, time, path
  length, safety interventions).
- Recommended arena: at least 3 × 3 m (training maps were 6 × 6 m with start-to-goal ≥ 2.5 m), soft walls (cardboard),
  box obstacles 0.3–1.0 m. The exact size follows the space the team can use; the YAML records it.
- `deploy` with the Wi-Fi backend requires `--goal` (there is no simulated world to take a goal from); a
  `--arena FILE --goal-index N` option takes it from the arena file instead.

### Tests (no hardware)

- `tests/wifi_stub_robot.py`: a fake robot speaking the protocol over localhost UDP (scan of a known layout, simple
  odometry, its own watchdog).
- `tests/test_wifi_bridge.py`: codec round-trips; malformed/foreign packets ignored; scan resampled correctly
  (an obstacle in front shortens the forward beams); pose received; commands clamped and delivered; stop sends zeros;
  `is_connected` goes false when telemetry stops; the stub's watchdog stops it when commands stop; the keep-alive
  stops when the control loop stops; calibration with a 0.1 m/s limit yields a scale near 1.0 and never sends more
  than the limit; latency fields round-trip and the clock-offset estimate is within a few ms on localhost.
- Tests for the arena file → simulation `World` builder and the trial-log row writer.
- The existing suite (`python -m pytest tests`) and `python main.py safety-test` must still pass.

### Bring-up (in the build guide, following `docs/HARDWARE.md` §5)

Bench test with wheels off the ground (directions, e-stop, both watchdogs, LiDAR beam directions) → calibration on the
floor → low-speed trials in a small soft-walled arena with an operator on the e-stop → recorded trials.

## Left to the builder

- Exact pin assignment, firmware structure, PI gains (tuned on the bench).
- Exact motor driver model, within the stall-current rule above.
- Exact byte layout of the protocol (documented in `docs/WIFI_PROTOCOL.md`).
- Chassis layout and mounting details, within the 30 cm circle with the LiDAR on top and unobstructed.
