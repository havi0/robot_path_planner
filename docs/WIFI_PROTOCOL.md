# Wi-Fi robot protocol (laptop ⇄ ESP32)

UDP, one datagram per message. The robot creates a Wi-Fi access point (`pathbot`, robot IP
`192.168.4.1`, port `4210`); the laptop joins it. Implemented by `backends/wifi_protocol.py`
(laptop), `firmware/esp32_robot/include/protocol.h` (robot) and `backends/wifi_sim_robot.py`
(virtual robot). Tests: `tests/test_wifi_bridge.py`.

All fields little-endian. Every message starts with an 8-byte header:

| Field | Type | Value |
|---|---|---|
| magic | u16 | `0x5250` ("PR") |
| version | u8 | `1` |
| type | u8 | 1 HELLO, 2 HELLO_ACK, 3 COMMAND, 4 TELEMETRY |
| seq | u32 | sender's sequence number |

Packets with the wrong magic, version or length are dropped.

## HELLO (laptop → robot, 26-byte body)

`laptop_time_us u64, wheel_base f32 (m), wheel_radius f32 (m), max_v f32 (m/s), max_w f32 (rad/s), cmd_timeout_ms u16`

Sent until acknowledged. Sets the geometry, the **firmware speed limits** and the **watchdog timeout**
(both from `config/robot_profile.yaml`).

## HELLO_ACK (robot → laptop, 18-byte body)

`echo_laptop_time_us u64, robot_time_us u64, fw_version u16`

## COMMAND (laptop → robot, 12-byte body)

`v f32 (m/s), w f32 (rad/s), based_on u32`

`based_on` = sequence number of the TELEMETRY the decision was computed from. The robot clamps
`v`, `w` to the HELLO limits **after** the laptop's calibration scaling. The laptop re-sends the last
command at 10 Hz while its control loop is alive and stops re-sending after `command_timeout`, so a
frozen program still trips the firmware watchdog.

## TELEMETRY (robot → laptop, 58-byte body + scan), 10 Hz

| Field | Type | Meaning |
|---|---|---|
| robot_time_us | u64 | robot clock when sent |
| scan_time_us | u64 | robot clock when the last full LiDAR revolution completed |
| x, y, theta | f32 ×3 | wheel odometry (m, m, rad), starts at 0 |
| v, w | f32 ×2 | measured velocity |
| flags | u16 | bit 0 e-stop pressed, bit 1 watchdog stopped the motors, bit 2 LiDAR fault, bit 3 low battery, bit 4 bumper pressed left, bit 5 bumper pressed right (both = head-on; a press is latched until the next telemetry, and the firmware refuses forward motion while pressed) |
| battery_mv | u16 | battery voltage (0 = not wired) |
| last_cmd_seq | u32 | last COMMAND applied |
| last_cmd_based_on | u32 | its `based_on` |
| last_cmd_applied_us | u64 | robot clock when it was applied |
| n_bins | u16 | number of scan bins (360) |
| ranges | u16 × n_bins | closest return per bin in mm, 0 = no return |

Bin *i* covers [i, i+1) × 360/n_bins degrees **counter-clockwise** from the LiDAR's 0° mark (the
firmware converts the YDLIDAR's clockwise angles). `scan_angle_offset_deg` in the robot profile
rotates this so 0° is the robot's front.

## Full-loop latency without clock synchronisation

latency = `last_cmd_applied_us` − `scan_time_us` of the telemetry named by `last_cmd_based_on`.
Both are robot-clock times, so it covers scan → Wi-Fi → policy + shield on the laptop → Wi-Fi → motors,
and needs no laptop/robot clock offset. `WifiBackend.latency_summary()` reports mean and maximum; the
trial log stores them per run.
