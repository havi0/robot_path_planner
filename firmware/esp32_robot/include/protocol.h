// Wire protocol - mirrors backends/wifi_protocol.py and docs/WIFI_PROTOCOL.md exactly.
// ESP32 is little-endian, so packed structs match the Python struct formats byte for byte.
#pragma once
#include <stdint.h>

static const uint16_t PROTO_MAGIC = 0x5250;   // "PR"
static const uint8_t PROTO_VERSION = 1;
enum : uint8_t { MSG_HELLO = 1, MSG_HELLO_ACK = 2, MSG_COMMAND = 3, MSG_TELEMETRY = 4 };

enum : uint16_t {
  FLAG_ESTOP = 1 << 0,        // physical e-stop pressed (motor power cut)
  FLAG_WATCHDOG = 1 << 1,     // no command within cmd_timeout -> motors stopped
  FLAG_LIDAR_FAULT = 1 << 2,  // no complete LiDAR revolution recently
  FLAG_LOW_BATTERY = 1 << 3,
  FLAG_BUMP_LEFT = 1 << 4,    // front bumper pressed on the left (latched until the next telemetry)
  FLAG_BUMP_RIGHT = 1 << 5,   // front bumper pressed on the right (single switch: LEFT only)
};

#pragma pack(push, 1)
struct Header { uint16_t magic; uint8_t version; uint8_t type; uint32_t seq; };

struct HelloBody {            // laptop -> robot
  uint64_t laptop_time_us; float wheel_base; float wheel_radius; float max_v; float max_w; uint16_t cmd_timeout_ms;
};
struct HelloAckBody {         // robot -> laptop
  uint64_t echo_laptop_time_us; uint64_t robot_time_us; uint16_t fw_version;
};
struct CommandBody {          // laptop -> robot
  float v; float w; uint32_t based_on;
};
struct TelemetryBody {        // robot -> laptop, followed by n_bins x uint16 ranges (mm, 0 = no return)
  uint64_t robot_time_us; uint64_t scan_time_us;
  float x; float y; float theta; float v; float w;
  uint16_t flags; uint16_t battery_mv;
  uint32_t last_cmd_seq; uint32_t last_cmd_based_on; uint64_t last_cmd_applied_us;
  uint16_t n_bins;
};
#pragma pack(pop)

static_assert(sizeof(Header) == 8, "header size");
static_assert(sizeof(HelloBody) == 26, "hello size");
static_assert(sizeof(HelloAckBody) == 18, "ack size");
static_assert(sizeof(CommandBody) == 12, "command size");
static_assert(sizeof(TelemetryBody) == 58, "telemetry size");   // = struct.calcsize("<QQfffffHHIIQH")
