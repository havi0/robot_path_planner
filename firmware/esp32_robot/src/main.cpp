// ESP32 firmware for the low-cost path-planner robot.
//
// The robot is "dumb but safe": it streams the LiDAR scan + wheel odometry to the laptop and drives
// the wheels at the velocity the laptop asks for. The trained policy and the safety shield run on
// the laptop (backends/wifi_backend.py). Safety layers here:
//   * firmware watchdog: no valid COMMAND within cmd_timeout -> wheels stop (FLAG_WATCHDOG)
//   * speed limits from HELLO are applied AFTER the laptop's calibration scaling
//   * e-stop sense: the physical e-stop cuts motor power by itself; this only reports it
//   * bumper reflex: while the front bumper is pressed (and BUMPER_HOLD_MS after), forward motion is
//     refused right here, without waiting for the laptop; the press is reported (FLAG_BUMP_*)
//
// Protocol: docs/WIFI_PROTOCOL.md (include/protocol.h). Wiring and tuning: docs/BUILD_GUIDE.md.
// NOTE: written against the YDLIDAR X2 and TB6612FNG / DRV8833 datasheets; it has not yet run on the real
// robot. Follow the bench-test steps in the build guide before putting the robot on the floor.

#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include <esp_timer.h>
#include <math.h>
#include "config.h"
#include "protocol.h"

// ------------------------------------------------------------------ state
static WiFiUDP udp;
static IPAddress clientIp;
static uint16_t clientPort = 0;

static float wheelBase = 0.20f, wheelRadius = 0.0325f, maxV = 0.10f, maxW = 0.5f;
static uint32_t cmdTimeoutMs = DEFAULT_CMD_TIMEOUT_MS;
static bool helloSeen = false;

static float cmdV = 0, cmdW = 0;
static uint32_t lastCmdMs = 0;
static uint32_t lastCmdSeq = 0, lastCmdBasedOn = 0;
static uint64_t lastCmdAppliedUs = 0;
static bool watchdogTripped = false;

static volatile int32_t encLeft = 0, encRight = 0;
static portMUX_TYPE encMux = portMUX_INITIALIZER_UNLOCKED;
static int32_t prevLeft = 0, prevRight = 0;
static float wL = 0, wR = 0;              // measured wheel speeds (rad/s, filtered)
static float iL = 0, iR = 0;              // PI integrators
static float odoX = 0, odoY = 0, odoTh = 0, odoV = 0, odoW = 0;

static uint16_t scanBuild[SCAN_BINS], scanDone[SCAN_BINS];
static uint64_t scanDoneUs = 0;
static uint32_t lastRevMs = 0;
static uint32_t telemetrySeq = 0;

static uint16_t bumpNow = 0, bumpLatched = 0;   // FLAG_BUMP_* bits: debounced state / pressed since last telemetry
static uint32_t bumpReleasedMs = 0;

static inline uint64_t nowUs() { return (uint64_t)esp_timer_get_time(); }

// ------------------------------------------------------------------ encoders (x2 quadrature on channel A)
static void IRAM_ATTR isrLeft() {
  int d = (digitalRead(LEFT_ENC_A) == digitalRead(LEFT_ENC_B)) ? -1 : 1;
  portENTER_CRITICAL_ISR(&encMux); encLeft += LEFT_REVERSED ? -d : d; portEXIT_CRITICAL_ISR(&encMux);
}
static void IRAM_ATTR isrRight() {
  int d = (digitalRead(RIGHT_ENC_A) == digitalRead(RIGHT_ENC_B)) ? -1 : 1;
  portENTER_CRITICAL_ISR(&encMux); encRight += RIGHT_REVERSED ? -d : d; portEXIT_CRITICAL_ISR(&encMux);
}

// ------------------------------------------------------------------ motors (TB6612FNG)
static const int PWM_MAX = (1 << PWM_BITS) - 1;

static void pwmSetup(int pin, int channel) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  (void)channel; ledcAttach(pin, PWM_FREQ, PWM_BITS);
#else
  ledcSetup(channel, PWM_FREQ, PWM_BITS); ledcAttachPin(pin, channel);
#endif
}
static void pwmWrite(int pin, int channel, int duty) {
#if defined(ESP_ARDUINO_VERSION_MAJOR) && ESP_ARDUINO_VERSION_MAJOR >= 3
  (void)channel; ledcWrite(pin, duty);
#else
  (void)pin; ledcWrite(channel, duty);
#endif
}

static void setMotor(int pwmPin, int ch, int in1, int in2, bool reversed, float duty) {
  duty = constrain(duty, -1.0f, 1.0f);
  if (reversed) duty = -duty;
  int mag = (int)(fabsf(duty) * PWM_MAX);
#if MOTOR_DRIVER == DRIVER_TB6612
  if (duty > 0) { digitalWrite(in1, HIGH); digitalWrite(in2, LOW); }
  else if (duty < 0) { digitalWrite(in1, LOW); digitalWrite(in2, HIGH); }
  else { digitalWrite(in1, LOW); digitalWrite(in2, LOW); }      // coast
  pwmWrite(pwmPin, ch, mag);
#elif MOTOR_DRIVER == DRIVER_PWM_DIR
  (void)in2;
  digitalWrite(in1, duty >= 0 ? HIGH : LOW);
  pwmWrite(pwmPin, ch, duty == 0 ? 0 : mag);
#elif MOTOR_DRIVER == DRIVER_IN_IN
  (void)pwmPin;                                                  // IN1/IN2 are the PWM channels ch*2, ch*2+1
  pwmWrite(in1, 2 + ch * 2, duty > 0 ? mag : 0);
  pwmWrite(in2, 3 + ch * 2, duty < 0 ? mag : 0);                 // both 0 = coast
#else
#error "MOTOR_DRIVER must be DRIVER_TB6612, DRIVER_PWM_DIR or DRIVER_IN_IN"
#endif
}

static void stopMotors() {
  setMotor(LEFT_PWM, 0, LEFT_IN1, LEFT_IN2, false, 0);
  setMotor(RIGHT_PWM, 1, RIGHT_IN1, RIGHT_IN2, false, 0);
  iL = iR = 0;
}

static float wheelDuty(float target, float measured, float &integ, float dt) {
  if (fabsf(target) < 0.05f) { integ = 0; return 0; }
  float ff = (KFF > 0 ? KFF : 1.0f / MAX_WHEEL_RADPS) * target;
#if !HAS_ENCODERS
  (void)measured; (void)dt; integ = 0;                           // open loop: no speed feedback
  if (fabsf(ff) < MIN_DUTY) ff = (ff >= 0 ? 1 : -1) * MIN_DUTY;
  return constrain(ff, -1.0f, 1.0f);
#endif
  float e = target - measured;
  integ = constrain(integ + KI * e * dt, -0.4f, 0.4f);           // anti-windup
  float d = ff + KP * e + integ;
  if (fabsf(d) < MIN_DUTY) d = (d >= 0 ? 1 : -1) * MIN_DUTY;    // overcome static friction
  return constrain(d, -1.0f, 1.0f);
}

// ------------------------------------------------------------------ safety inputs
static void readBumper() {
  static uint16_t raw = 0, stable = 0; static uint32_t changedMs = 0;
  uint16_t r = 0;
#if BUMPER_LEFT_PIN >= 0
  if (digitalRead(BUMPER_LEFT_PIN) == LOW) r |= FLAG_BUMP_LEFT;
#endif
#if BUMPER_RIGHT_PIN >= 0
  if (digitalRead(BUMPER_RIGHT_PIN) == LOW) r |= FLAG_BUMP_RIGHT;
#endif
  uint32_t now = millis();
  if (r != raw) { raw = r; changedMs = now; }
  if (now - changedMs >= BUMPER_DEBOUNCE_MS && stable != raw) {
    if (stable && !raw) bumpReleasedMs = now;
    stable = raw;
  }
  bumpNow = stable;
  bumpLatched |= stable;
}

static bool forwardBlocked() {
  return bumpNow || (bumpReleasedMs && millis() - bumpReleasedMs < BUMPER_HOLD_MS);
}

static bool estopPressed() {
#if ESTOP_SENSE_PIN >= 0
  return analogReadMilliVolts(ESTOP_SENSE_PIN) < ESTOP_SENSE_THRESHOLD_MV;
#else
  return false;
#endif
}

static uint16_t batteryMv() {
#if BATTERY_PIN >= 0
  return (uint16_t)(analogReadMilliVolts(BATTERY_PIN) * BATTERY_DIVIDER);
#else
  return 0;
#endif
}

// ------------------------------------------------------------------ LiDAR (YDLIDAR X2 packet parser)
// Packet: AA 55 | CT | LSN | FSA(2) | LSA(2) | CS(2) | LSN x Si(2). Little-endian.
//   distance_mm = Si / 4;  angles in degrees CLOCKWISE: (FSA >> 1) / 64 ... (LSA >> 1) / 64
//   triangulation correction: atan(21.8 * (155.3 - d) / (155.3 * d)) degrees (0 when d == 0)
//   CT bit 0 = first packet of a new revolution.  CS = XOR of all 16-bit words except CS itself.
static uint8_t pkt[10 + 2 * 255];
static int pktLen = 0, pktNeed = 0;

static void finishRevolution() {
  memcpy(scanDone, scanBuild, sizeof(scanDone));
  memset(scanBuild, 0, sizeof(scanBuild));
  scanDoneUs = nowUs();
  lastRevMs = millis();
}

static void handlePacket() {
  uint8_t ct = pkt[2], lsn = pkt[3];
  uint16_t fsa = pkt[4] | (pkt[5] << 8), lsa = pkt[6] | (pkt[7] << 8), cs = pkt[8] | (pkt[9] << 8);
  uint16_t x = 0x55AA ^ (uint16_t)(ct | (lsn << 8)) ^ fsa ^ lsa;
  for (int i = 0; i < lsn; i++) x ^= (uint16_t)(pkt[10 + 2 * i] | (pkt[11 + 2 * i] << 8));
  if (x != cs) return;                                           // corrupted packet
  if (ct & 0x01) { finishRevolution(); return; }
  float a0 = (fsa >> 1) / 64.0f, a1 = (lsa >> 1) / 64.0f;
  float diff = a1 - a0;
  if (diff < 0) diff += 360.0f;
  for (int i = 0; i < lsn; i++) {
    uint16_t d = (pkt[10 + 2 * i] | (pkt[11 + 2 * i] << 8)) / 4;
    if (d < LIDAR_MIN_MM || d > LIDAR_MAX_MM) continue;
    float corr = atanf(21.8f * (155.3f - d) / (155.3f * d)) * 57.2958f;
    float cw = a0 + (lsn > 1 ? diff * i / (lsn - 1) : 0) + corr;
    float ccw = fmodf(720.0f - cw, 360.0f);                       // protocol uses counter-clockwise bins
    int bin = ((int)(ccw * SCAN_BINS / 360.0f)) % SCAN_BINS;
    if (scanBuild[bin] == 0 || d < scanBuild[bin]) scanBuild[bin] = d;   // keep the closest return
  }
}

static void readLidar() {
  while (Serial2.available()) {
    uint8_t b = Serial2.read();
    if (pktLen == 0) { if (b == 0xAA) pkt[pktLen++] = b; continue; }
    if (pktLen == 1) { if (b == 0x55) pkt[pktLen++] = b; else pktLen = 0; continue; }
    pkt[pktLen++] = b;
    if (pktLen == 4) pktNeed = 10 + 2 * pkt[3];
    if (pktLen >= 10 && pktLen == pktNeed) { handlePacket(); pktLen = 0; }
    if (pktLen >= (int)sizeof(pkt)) pktLen = 0;
  }
}

// ------------------------------------------------------------------ network
static uint8_t rx[64];
static uint8_t tx[sizeof(Header) + sizeof(TelemetryBody) + 2 * SCAN_BINS];

static void handleUdp() {
  int n = udp.parsePacket();
  if (n <= 0) return;
  int len = udp.read(rx, sizeof(rx));
  if (len < (int)sizeof(Header)) return;
  Header h; memcpy(&h, rx, sizeof(h));
  if (h.magic != PROTO_MAGIC || h.version != PROTO_VERSION) return;
  if (h.type == MSG_HELLO && len == (int)(sizeof(Header) + sizeof(HelloBody))) {
    HelloBody b; memcpy(&b, rx + sizeof(Header), sizeof(b));
    if (b.wheel_base > 0.05f && b.wheel_base < 1.0f) wheelBase = b.wheel_base;
    if (b.wheel_radius > 0.005f && b.wheel_radius < 0.2f) wheelRadius = b.wheel_radius;
    maxV = constrain(b.max_v, 0.0f, 0.5f);
    maxW = constrain(b.max_w, 0.0f, 3.0f);
    cmdTimeoutMs = constrain(b.cmd_timeout_ms, 100, 2000);
    helloSeen = true;
    clientIp = udp.remoteIP(); clientPort = udp.remotePort();
    Header oh = {PROTO_MAGIC, PROTO_VERSION, MSG_HELLO_ACK, h.seq};
    HelloAckBody ab = {b.laptop_time_us, nowUs(), FW_VERSION};
    uint8_t out[sizeof(oh) + sizeof(ab)];
    memcpy(out, &oh, sizeof(oh)); memcpy(out + sizeof(oh), &ab, sizeof(ab));
    udp.beginPacket(clientIp, clientPort); udp.write(out, sizeof(out)); udp.endPacket();
  } else if (h.type == MSG_COMMAND && len == (int)(sizeof(Header) + sizeof(CommandBody)) && helloSeen) {
    CommandBody c; memcpy(&c, rx + sizeof(Header), sizeof(c));
    if (!isfinite(c.v) || !isfinite(c.w)) return;
    cmdV = constrain(c.v, -maxV, maxV);                         // firmware clamp AFTER calibration scaling
    cmdW = constrain(c.w, -maxW, maxW);
    lastCmdMs = millis();
    lastCmdSeq = h.seq; lastCmdBasedOn = c.based_on; lastCmdAppliedUs = nowUs();
    watchdogTripped = false;
    clientIp = udp.remoteIP(); clientPort = udp.remotePort();
  }
}

static void sendTelemetry(uint16_t flags) {
  if (clientPort == 0) return;
  Header h = {PROTO_MAGIC, PROTO_VERSION, MSG_TELEMETRY, ++telemetrySeq};
  TelemetryBody b;
  b.robot_time_us = nowUs(); b.scan_time_us = scanDoneUs;
  b.x = odoX; b.y = odoY; b.theta = odoTh; b.v = odoV; b.w = odoW;
  b.flags = flags; b.battery_mv = batteryMv();
  b.last_cmd_seq = lastCmdSeq; b.last_cmd_based_on = lastCmdBasedOn; b.last_cmd_applied_us = lastCmdAppliedUs;
  b.n_bins = SCAN_BINS;
  size_t o = 0;
  memcpy(tx + o, &h, sizeof(h)); o += sizeof(h);
  memcpy(tx + o, &b, sizeof(b)); o += sizeof(b);
  memcpy(tx + o, scanDone, sizeof(scanDone)); o += sizeof(scanDone);
  udp.beginPacket(clientIp, clientPort); udp.write(tx, o); udp.endPacket();
}

// ------------------------------------------------------------------ setup / loop
void setup() {
  Serial.begin(115200);
#if MOTOR_DRIVER == DRIVER_IN_IN
  pwmSetup(LEFT_IN1, 2); pwmSetup(LEFT_IN2, 3); pwmSetup(RIGHT_IN1, 4); pwmSetup(RIGHT_IN2, 5);
#else
  pinMode(LEFT_IN1, OUTPUT); pinMode(RIGHT_IN1, OUTPUT);
  #if MOTOR_DRIVER == DRIVER_TB6612
  pinMode(LEFT_IN2, OUTPUT); pinMode(RIGHT_IN2, OUTPUT);
  #endif
  pwmSetup(LEFT_PWM, 0); pwmSetup(RIGHT_PWM, 1);
#endif
  if (MOTOR_STBY >= 0) { pinMode(MOTOR_STBY, OUTPUT); digitalWrite(MOTOR_STBY, HIGH); }
  stopMotors();
#if HAS_ENCODERS
  pinMode(LEFT_ENC_A, INPUT); pinMode(LEFT_ENC_B, INPUT); pinMode(RIGHT_ENC_A, INPUT); pinMode(RIGHT_ENC_B, INPUT);
  attachInterrupt(digitalPinToInterrupt(LEFT_ENC_A), isrLeft, CHANGE);
  attachInterrupt(digitalPinToInterrupt(RIGHT_ENC_A), isrRight, CHANGE);
#endif
#if BUMPER_LEFT_PIN >= 0
  pinMode(BUMPER_LEFT_PIN, INPUT_PULLUP);
#endif
#if BUMPER_RIGHT_PIN >= 0
  pinMode(BUMPER_RIGHT_PIN, INPUT_PULLUP);
#endif
  Serial2.begin(LIDAR_BAUD, SERIAL_8N1, LIDAR_RX_PIN, LIDAR_TX_PIN);
  memset(scanBuild, 0, sizeof(scanBuild)); memset(scanDone, 0, sizeof(scanDone));
  WiFi.mode(WIFI_AP);
  WiFi.softAP(WIFI_SSID, WIFI_PASSWORD);
  udp.begin(UDP_PORT);
  Serial.printf("pathbot fw %d: Wi-Fi '%s' at %s, UDP %d\n", FW_VERSION, WIFI_SSID,
                WiFi.softAPIP().toString().c_str(), UDP_PORT);
}

// USB bench test (no Wi-Fi needed): type a key in the serial monitor, the motors run for 2 s.
// f/b = both forward/back, l/r = left/right wheel only, + / - = speed, any other key = stop.
static float benchDuty = 0.5f, benchL = 0, benchR = 0;
static uint32_t benchUntil = 0;
static void handleBenchKeys(uint32_t now) {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n' || c == '\r') continue;
    benchL = benchR = 0;
    if (c == '+') { benchDuty = fminf(benchDuty + 0.1f, 1.0f); Serial.printf("bench speed %.0f%%\n", benchDuty * 100); continue; }
    if (c == '-') { benchDuty = fmaxf(benchDuty - 0.1f, 0.1f); Serial.printf("bench speed %.0f%%\n", benchDuty * 100); continue; }
    if (c == 'f') benchL = benchR = benchDuty;
    else if (c == 'b') benchL = benchR = -benchDuty;
    else if (c == 'l') benchL = benchDuty;
    else if (c == 'r') benchR = benchDuty;
    benchUntil = (benchL != 0 || benchR != 0) ? now + 2000 : 0;
    Serial.printf("bench: left %.0f%%  right %.0f%%\n", benchL * 100, benchR * 100);
    if (!benchUntil) stopMotors();
  }
}

void loop() {
  static uint32_t lastControl = 0, lastTelemetry = 0, lastPrint = 0;
  readLidar();
  handleUdp();
  readBumper();
  uint32_t now = millis();
  handleBenchKeys(now);
  if (benchUntil && now < benchUntil && !estopPressed()) {        // bench test overrides Wi-Fi commands
    setMotor(LEFT_PWM, 0, LEFT_IN1, LEFT_IN2, LEFT_REVERSED, benchL);
    setMotor(RIGHT_PWM, 1, RIGHT_IN1, RIGHT_IN2, RIGHT_REVERSED, benchR);
    return;
  }
  if (benchUntil) { benchUntil = 0; stopMotors(); Serial.println("bench: stop"); }

  if (now - lastControl >= 1000 / CONTROL_HZ) {
    float dt = (now - lastControl) / 1000.0f;
    lastControl = now;
    int32_t l, r;
    portENTER_CRITICAL(&encMux); l = encLeft; r = encRight; portEXIT_CRITICAL(&encMux);
#if HAS_ENCODERS
    float k = 2.0f * PI / ENCODER_COUNTS_PER_REV / dt;
    wL = 0.6f * wL + 0.4f * (l - prevLeft) * k;                   // light low-pass
    wR = 0.6f * wR + 0.4f * (r - prevRight) * k;
#else
    // no encoders: assume the wheels do what they were told last period (dead reckoning; drifts)
    (void)l; (void)r;
#endif
    prevLeft = l; prevRight = r;

    // odometry from measured wheel speeds (exact arc)
    odoV = wheelRadius * (wR + wL) / 2.0f;
    odoW = wheelRadius * (wR - wL) / wheelBase;
    if (fabsf(odoW) < 1e-6f) { odoX += odoV * cosf(odoTh) * dt; odoY += odoV * sinf(odoTh) * dt; }
    else {
      float th2 = odoTh + odoW * dt;
      odoX += odoV / odoW * (sinf(th2) - sinf(odoTh));
      odoY -= odoV / odoW * (cosf(th2) - cosf(odoTh));
    }
    odoTh = atan2f(sinf(odoTh + odoW * dt), cosf(odoTh + odoW * dt));

    bool estop = estopPressed();
    if (!helloSeen || now - lastCmdMs > cmdTimeoutMs) { if (helloSeen && (cmdV != 0 || cmdW != 0)) watchdogTripped = true; cmdV = cmdW = 0; }
    float v = cmdV;
    if (v > 0 && forwardBlocked()) v = 0;                          // bumper reflex: never push into what we touched
    if (estop || (v == 0 && cmdW == 0)) {
      stopMotors();
#if !HAS_ENCODERS
      wL = wR = 0;
#endif
    } else {
      float tL = (v - cmdW * wheelBase / 2.0f) / wheelRadius;      // wheel targets (rad/s)
      float tR = (v + cmdW * wheelBase / 2.0f) / wheelRadius;
#if !HAS_ENCODERS
      float lim = MAX_WHEEL_RADPS;                                 // open loop: assume the target is reached
      wL = constrain(tL, -lim, lim); wR = constrain(tR, -lim, lim);
#endif
      setMotor(LEFT_PWM, 0, LEFT_IN1, LEFT_IN2, LEFT_REVERSED, wheelDuty(tL, wL, iL, dt));
      setMotor(RIGHT_PWM, 1, RIGHT_IN1, RIGHT_IN2, RIGHT_REVERSED, wheelDuty(tR, wR, iR, dt));
    }
  }

  if (now - lastTelemetry >= 1000 / TELEMETRY_HZ) {
    lastTelemetry = now;
    uint16_t flags = 0;
    if (estopPressed()) flags |= FLAG_ESTOP;
    if (watchdogTripped) flags |= FLAG_WATCHDOG;
    if (now - lastRevMs > 1000) flags |= FLAG_LIDAR_FAULT;
    uint16_t mv = batteryMv();
    if (mv > 0 && mv < LOW_BATTERY_MV) flags |= FLAG_LOW_BATTERY;
    flags |= bumpLatched; bumpLatched = 0;                         // a short press is never missed
    sendTelemetry(flags);
  }

  if (now - lastPrint >= 1000) {                                 // serial monitor: bench-test helper
    lastPrint = now;
    int32_t l, r;
    portENTER_CRITICAL(&encMux); l = encLeft; r = encRight; portEXIT_CRITICAL(&encMux);
    int front = scanDone[0];
    Serial.printf("ticks L=%ld R=%ld | wheel rad/s L=%.2f R=%.2f | odom %.2f %.2f %.0fdeg | front %dmm | "
                  "client %s | estop %d | bumper %s%s | batt %umV\n", (long)l, (long)r, wL, wR, odoX, odoY, odoTh * 57.3f, front,
                  clientPort ? "yes" : "no", estopPressed(), (bumpNow & FLAG_BUMP_LEFT) ? "L" : "-",
                  (bumpNow & FLAG_BUMP_RIGHT) ? "R" : "-", batteryMv());
  }
}
