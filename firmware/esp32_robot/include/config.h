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

// ---- Motor driver (TB6612FNG) ----
#define LEFT_PWM 25
#define LEFT_IN1 26
#define LEFT_IN2 27
#define RIGHT_PWM 14
#define RIGHT_IN1 12               // GPIO12 is a strapping pin: keep it LOW at boot (TB6612 input, fine)
#define RIGHT_IN2 13
#define MOTOR_STBY 4               // or tie STBY to 3.3 V and set this to -1
#define PWM_FREQ 20000
#define PWM_BITS 10                // duty 0..1023
#define LEFT_REVERSED false        // flip if a wheel turns the wrong way on the bench test
#define RIGHT_REVERSED true        // motors are mirrored on a differential base

// ---- Encoders (Hall quadrature on the JGA25-370) ----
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
#define MAX_WHEEL_RADPS 18.0f      // wheel speed at full duty (e.g. 170 rpm motor -> 17.8 rad/s); measure on the bench
#define KP 0.04f                   // tune on the bench (wheels off the ground)
#define KI 0.4f
#define MIN_DUTY 0.12f             // smallest duty that actually turns the wheel (overcomes friction)

// ---- Safety ----
#define DEFAULT_CMD_TIMEOUT_MS 500 // overwritten by HELLO from the laptop
#define ESTOP_SENSE_PIN 33         // reads motor-side voltage through a divider: LOW = e-stop pressed; -1 = not wired
#define ESTOP_SENSE_THRESHOLD_MV 1500

// ---- Battery (3S Li-ion through a 100k / 22k divider) ----
#define BATTERY_PIN 32             // -1 = not wired
#define BATTERY_DIVIDER (122.0f / 22.0f)
#define LOW_BATTERY_MV 10500       // 3.5 V per cell

#define TELEMETRY_HZ 10
#define FW_VERSION 1
