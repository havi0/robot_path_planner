// Robot build configuration. Change these to match YOUR wiring and parts (docs/BUILD_GUIDE.md).
#pragma once

// ---- Wi-Fi access point created by the robot (the laptop joins this network) ----
#define WIFI_SSID "pathbot"
#define WIFI_PASSWORD "pathbot123"   // at least 8 characters; change it
#define UDP_PORT 4210

// ---- LiDAR (YDLIDAR X2 / X2L: UART 115200 8N1, data only) ----
#define LIDAR_RX_PIN 16            // LiDAR TX -> ESP32 GPIO16 (check logic level, see build guide)
#define LIDAR_TX_PIN 17            // unused by the X2 (it streams on power-up)
#define LIDAR_BAUD 115200
#define SCAN_BINS 360              // 1-degree bins sent to the laptop
#define LIDAR_MAX_MM 8000
#define LIDAR_MIN_MM 100   // X2 cannot measure closer; tiny values are noise

// ---- Motor driver ----
// Pick the type that matches the pin labels on YOUR driver board:
//   DRIVER_TB6612   PWM + IN1 + IN2 per motor (TB6612FNG boards: PWMA/AIN1/AIN2, PWMB/BIN1/BIN2)
//   DRIVER_PWM_DIR  PWM + one direction pin per motor (labels like PWM1/DIR1, E1/M1, EN/PH - many DFRobot
//                   and L298P shields). Wire DIR to the *_IN1 pin; *_IN2 is unused.
//   DRIVER_IN_IN    two inputs per motor, both PWM, no separate PWM pin (DRV8833, MX1508, L9110:
//                   IN1/IN2/IN3/IN4). Wire IN1/IN2 to *_IN1/*_IN2; *_PWM is unused.
#define DRIVER_TB6612 1
#define DRIVER_PWM_DIR 2
#define DRIVER_IN_IN 3
#define MOTOR_DRIVER DRIVER_PWM_DIR    // DFRobot DRI0044: PWM1/DIR1, PWM2/DIR2 (no STBY pin)
#define LEFT_PWM 25
#define LEFT_IN1 26
#define LEFT_IN2 27
#define RIGHT_PWM 14
#define RIGHT_IN1 13               // DIR2 (GPIO13; avoids strapping pin GPIO12). TB6612-style boards: use 12 + IN2 13
#define RIGHT_IN2 13
#define MOTOR_STBY -1              // DRI0044 has no STBY pin (TB6612-style boards: 4)
#define PWM_FREQ 20000
#define PWM_BITS 10                // duty 0..1023
#define LEFT_REVERSED false        // flip if a wheel turns the wrong way on the bench test
#define RIGHT_REVERSED true        // motors are mirrored on a differential base

// ---- Encoders (Hall quadrature, e.g. JGA25-370 with encoder) ----
// Motors WITHOUT encoders (yellow BO motors, plain N20): set HAS_ENCODERS 0. The wheels then run
// open-loop (duty = speed / MAX_WHEEL_RADPS) and odometry is dead reckoning from the commanded
// speed: it drifts, so measure MAX_WHEEL_RADPS well and run `calibrate`. Encoders are much better.
#define HAS_ENCODERS 0             // safe default until encoders are confirmed wired (1 = closed-loop)
#define LEFT_ENC_A 34              // GPIO34-39 are input-only with NO pull-ups: add 10k to 3.3 V if needed
#define LEFT_ENC_B 35
#define RIGHT_ENC_A 36
#define RIGHT_ENC_B 39
// counts per WHEEL revolution with both edges of channel A counted:
//   = 2 x (motor PPR, usually 11) x (gear ratio from the seller page)   e.g. 2 x 11 x 34 = 748
// Measure it: mark the wheel, turn it exactly 10 times by hand, read "ticks" on the serial monitor / 10.
#define ENCODER_COUNTS_PER_REV 748.0f

// ---- Speed control (per wheel, rad/s) ----
#define CONTROL_HZ 50
#define KFF 0.0f                   // feed-forward duty per rad/s; 0 = estimate from MAX_WHEEL_RADPS below
#define MAX_WHEEL_RADPS 15.7f      // 150 rpm motors (planned build) = 15.7 rad/s at full duty; measure on the bench
#define KP 0.04f                   // tune on the bench (wheels off the ground)
#define KI 0.4f
#define MIN_DUTY 0.12f             // smallest duty that actually turns the wheel (overcomes friction)

// ---- Bumper switch (optional, robot-vacuum style) ----
// Micro/limit switches on the front bumper, normally-open, wired between the pin and GND (internal
// pull-ups are used). One switch: wire it to BUMPER_LEFT_PIN and set BUMPER_RIGHT_PIN -1.
// When pressed the firmware itself refuses forward motion at once (reverse and turning still work) and
// reports the press to the laptop, which backs off, turns away and plans another way.
#define BUMPER_LEFT_PIN 18         // -1 = no bumper
#define BUMPER_RIGHT_PIN 19        // -1 = single switch / no bumper
#define BUMPER_DEBOUNCE_MS 15
#define BUMPER_HOLD_MS 300         // forward stays blocked this long after the switch is released

// ---- Safety ----
#define DEFAULT_CMD_TIMEOUT_MS 500 // overwritten by HELLO from the laptop
#define ESTOP_SENSE_PIN 33         // reads motor-side voltage through a divider: LOW = e-stop pressed; -1 = not wired
#define ESTOP_SENSE_THRESHOLD_MV 1500

// ---- Battery (3S Li-ion through a 100k / 22k divider) ----
#define BATTERY_PIN 32             // -1 = not wired
#define BATTERY_DIVIDER (122.0f / 22.0f)
#define LOW_BATTERY_MV 10500       // 3.5 V per cell

#define TELEMETRY_HZ 10
#define FW_VERSION 2
