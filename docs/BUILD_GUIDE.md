# Build guide: the low-cost Wi-Fi robot

A two-wheel robot with a 360° LiDAR and an ESP32. The ESP32 streams the scan and wheel odometry to a
laptop over Wi-Fi; the laptop runs the trained policy and the safety shield and sends the velocity back.
Design: `docs/superpowers/specs/2026-12-01-hardware-prototype-design.md`. Protocol: `docs/WIFI_PROTOCOL.md`.

**Rehearse first, without hardware:** in the app, Hardware Bridge → **Virtual Wi-Fi robot** → Connect, switch to Hardware
mode, arm, and deploy (with Route planning and Bumper reaction). Or on the command line: `python main.py virtual-robot`
in one terminal, then `python main.py monitor --backend wifi --robot-ip 127.0.0.1 --drive` in another. Every command below works
against the virtual robot exactly as against the real one.

## 1. Parts (≈ ₹8,000–12,000; prices checked 2026-12, change often)

| Part | Choose | Note |
|---|---|---|
| LiDAR | YDLIDAR X2 / X2L (360°, 8 m, UART) | Biggest cost; buy from a robotics shop (KitsGuru, Robu, Thinkrobotics) |
| Controller | ESP32 dev board (WROOM-32, "ESP32 DevKit V1") | With USB cable |
| Motors | 2 × JGA25-370 12 V **with Hall encoder**, 130–200 rpm | Note the gear ratio from the listing (needed for the encoder constant) |
| Wheels | 2 × 65 mm wheels for the motor shaft (usually 4 mm) + 1 ball caster | |
| Motor driver | TB6612FNG | If the motors' stall current is above ~1.2 A, use a stronger dual driver |
| Battery | 3 × genuine 18650 cells, 3S holder, 3S BMS, 12.6 V charger | Never use cells without the BMS |
| 5 V supply | LM2596 or Mini-560 buck converter | **Set to 5.0 V before connecting anything** |
| Body | Round acrylic/plywood plates **≤ 30 cm across**, spacers, motor brackets | The software assumes the robot fits a 30 cm circle |
| Safety | Latching mushroom e-stop (normally-closed contacts), 3 A fuse, on/off switch | |
| Bumper (optional) | 1–2 micro limit switches (with lever) behind a front bumper plate | Lets the robot creep into tight spots and react to touches (`--bumper`) |
| Misc | Wires, 470 µF capacitor, 10 kΩ resistors, 100 kΩ + 22 kΩ resistors | |

## 2. Wiring (matches `firmware/esp32_robot/include/config.h`)

```
Battery 3S ─ fuse 3A ─ switch ─┬─ E-STOP (NC) ─ TB6612 VM ── motors
                               └─ buck 5.0 V ─┬─ ESP32 5V/VIN
                                              └─ LiDAR 5V  (+470 µF across LiDAR power)
All grounds common.
```

| From | To ESP32 | Note |
|---|---|---|
| LiDAR TX | GPIO 16 | If the X2 outputs 5 V logic, use a 1 kΩ / 2 kΩ divider |
| TB6612 PWMA, AIN1, AIN2 | GPIO 25, 26, 27 | Left motor on AO1/AO2 |
| TB6612 PWMB, BIN1, BIN2 | GPIO 14, 12, 13 | Right motor on BO1/BO2 |
| TB6612 STBY | GPIO 4 | Or tie to 3.3 V and set `MOTOR_STBY -1` |
| TB6612 VCC | 3.3 V | VM goes to the motor supply after the e-stop |
| Left encoder A, B | GPIO 34, 35 | Encoder power from **3.3 V**; add 10 kΩ pull-ups to 3.3 V if counts don't change |
| Right encoder A, B | GPIO 36, 39 | Same |
| Motor-side voltage via 100 k / 22 k divider | GPIO 33 | E-stop sense (optional; `ESTOP_SENSE_PIN -1` if not wired) |
| Battery via 100 k / 22 k divider | GPIO 32 | Battery voltage (optional) |

| Bumper switch left / right | GPIO 18 / GPIO 19 | Normally-open switch between the pin and **GND** (internal pull-up). One switch: GPIO 18 only, set `BUMPER_RIGHT_PIN -1` |

**Other motor drivers.** Set `MOTOR_DRIVER` in `config.h` from the labels on your driver board:
`DRIVER_TB6612` (PWM + IN1 + IN2 per motor), `DRIVER_PWM_DIR` (PWM + DIR, also written E/M or EN/PH, common on
DFRobot and L298P boards: DIR goes to the `*_IN1` pin) or `DRIVER_IN_IN` (DRV8833 / MX1508 / L9110 with four IN pins:
wire them to `*_IN1` / `*_IN2`). All three are compile-tested.

**Motors without encoders** (yellow BO motors, plain N20): set `HAS_ENCODERS 0`. The wheels then run open-loop and the
robot estimates where it is from the commands it sent, which drifts, so measure `MAX_WHEEL_RADPS` (count wheel turns in
10 s at full speed) and run `calibrate`. Encoder motors are strongly recommended for good results.

Mount the LiDAR **in the centre, on top, with nothing taller around it**, its 0° mark facing the robot's front.

## 3. Firmware

1. `pip install platformio`
2. Edit `firmware/esp32_robot/include/config.h`: Wi-Fi password, `MOTOR_DRIVER`, `HAS_ENCODERS`, `ENCODER_COUNTS_PER_REV`
   (= 2 × 11 × gear ratio; then measure: turn a wheel 10 times by hand, read `ticks` on the serial monitor, divide by 10).
3. Robot on USB: `cd firmware/esp32_robot` → `pio run -t upload` → `pio device monitor`.
   You should see `pathbot fw 1: Wi-Fi 'pathbot' at 192.168.4.1` and a status line every second.

## 4. Bench test (wheels OFF the ground)

1. **Power:** measure 5.0 V at the buck output before plugging the ESP32/LiDAR in.
2. **Join the `pathbot` Wi-Fi** with the laptop. `python main.py monitor --backend wifi` (connects to 192.168.4.1).
3. **Directions:** drive with the arrow keys. Forward must turn both wheels forward; left must turn the robot left.
   Fix with `LEFT_REVERSED` / `RIGHT_REVERSED`.
4. **Encoders:** ticks must increase when the wheels turn forward.
5. **LiDAR:** put a box in front: the *front* beams must shorten. If another beam shortens, set
   `sensor.scan_angle_offset_deg` in `config/robot_profile.yaml` (e.g. 90 if the box shows up on the left).
6. **Watchdog:** while driving, close the monitor: wheels stop within 0.5 s. Then switch the laptop's Wi-Fi off while
   driving: wheels stop within 0.5 s (firmware watchdog).
7. **Bumper (if fitted):** press a switch by hand: the serial line shows `bumper L-` / `-R`, forward commands are refused
   while it is pressed (reverse still works) and the monitor counts the press.
8. **E-stop:** press it while driving: wheels stop immediately; the monitor shows the e-stop flag.
9. **Speed loop:** with `max_linear_speed 0.10`, the wheels should turn smoothly; if they oscillate, lower `KP`/`KI`.

## 5. Calibration (on the floor, clear area)

`python main.py calibrate --backend wifi` → measure the distance and rotation it asks for (tape measure) →
copy the two scale factors into `calibration:` in `config/robot_profile.yaml`. It calibrates at the speed limit
actually in force and keeps any earlier calibration, so it is safe to run in stage 1.

## 6. Speed stages (an operator holds the e-stop in every run)

| Stage | `limits` in robot_profile.yaml | Move on when |
|---|---|---|
| 1 | `max_linear_speed: 0.10`, `max_angular_speed: 0.5` | bench test passes and 5 floor runs without contact |
| 2 | 0.20 / 0.9 | 5 arena runs without contact or e-stop |
| 3 | 0.30 / 1.2 (what the policy was trained with) | ≥ 20 recorded trials happen here |

## 7. Trials and the sim-vs-real comparison

1. Build an arena (≥ 3 × 3 m, cardboard walls and boxes) and describe it in a YAML file like
   `arenas/example-3x3.yaml` (measure it from the floor).
2. Real run: `python main.py deploy --backend wifi --arena arenas/your-arena.yaml --goal-index 0 --model <model>`.
   After each run it asks for the outcome (success / contact / e-stop / timeout; the robot has no bumper) and the end
   position measured on the floor, and appends the trial to `results/real_trials.csv` (with the full-loop latency).
3. Simulated twin: `python main.py arena-sim --arena arenas/your-arena.yaml --model <model>`.
4. Comparison: `python main.py sim-vs-real` → per-goal and overall success, Wilson interval, and the sim-to-real gap
   (target ≤ 15 points).

## Known limitations

* Wheel odometry drifts; success is judged on the measured end position, not odometry.
* The 2D LiDAR misses glass and objects above/below its plane; use cardboard, not glass, in the arena.
* With `--bumper` the shield lets the robot creep (6 cm/s) closer than its normal margin and relies on the switch to
  stop it. Never use `--bumper` (or the app's Bumper reaction) on a robot without the switch.
* The firmware has not yet run on the real parts; expect to tune `KP`, `KI`, `MIN_DUTY` and the encoder constant.
