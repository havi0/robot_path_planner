# LiDAR View (USB LiDAR mode) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** When the USB LiDAR is connected, the NEXUS Hardware page switches to a full LiDAR layout: a big canvas scan view of every raw point and a slim stats and preview side panel.

**Architecture:** The server adds the raw dense scan (already in `SensorReading.safety_ranges/angles`) and a scan rate to the hardware snapshot, only for `usb_lidar`. The frontend adds a `LidarView` canvas component and a `LidarSidePanel`. `HardwareBridge.tsx` renders them instead of the normal three-column layout when `hw.sensor_only` is set.

**Tech Stack:** Python/FastAPI (server), React + TypeScript + Tailwind, HTML canvas 2D (studio).

**Spec:** `docs/superpowers/specs/2026-12-12-lidar-view-design.md`

## Global Constraints

- Only `usb_lidar` mode changes; ROS 2 and loopback layouts stay byte-for-byte the same in behaviour.
- Points are sent rounded: angle in degrees to 0.1 (CCW from the front, -180..180), distance in mm (int).
- Nothing in this mode may drive motors (the existing arm/manual refusals stay).
- Default zoom 4 m; presets 1/2/4/8 m; fading history of the last 4 scans; colours red (near) to blue (far).
- Do not commit (the user has not asked for commits).

## Review Focus

- Empty scan (LiDAR covered, or 0 points): the view shows "no returns", the stats show "—", and nothing crashes. Test in Task 1 (`points == []`), Task 2 (guard in draw).
- LiDAR unplugged mid-session: the status goes to error and the layout falls back to the normal page with its error text. Existing behaviour; check by eye in Task 2.
- Freeze while the preview runs: the frozen points stay, while the stats and the arrow keep updating. Task 2 manual check.
- Hover beyond the zoom range or over empty space: the readout shows the cursor's angle and distance (not a point's). Task 2.
- A goal typed off-screen (e.g. 6 m at 2 m zoom): the goal marker is clamped to the edge, not lost. Task 2.

---

### Task 1: Raw points and scan rate in the hardware snapshot

**Files:**
- Modify: `server/hardware_service.py` (snapshot)
- Modify: `backends/usb_lidar_backend.py` (scan rate)
- Test: `tests/test_ydlidar.py`

**Interfaces:**
- Produces: `snapshot()["telemetry"]["points"]: list[[angle_deg: float, dist_mm: int]]`, present only when `kind == "usb_lidar"` (else absent).
  `snapshot()["lidar"]["rate_hz"]: float` (scans per second, smoothed).
  `UsbLidarBackend.rate_hz: float`.

- [ ] **Step 1: Write the failing test** `test_usb_lidar_snapshot_has_raw_points`. Use `_preview_bridge` with bins where bin 0 = 1000 and bin 90 = 500, all others 0. Assert `points` holds exactly 2 entries; one is about `[0.0, 1000]` and the other about `[90.0, 500]` (±1 degree). Assert `snap["lidar"]["rate_hz"] >= 0`. Second test, `test_usb_lidar_snapshot_empty_scan`: all bins 0 → `points == []`.
- [ ] **Step 2: Run** `python -m pytest -q tests/test_ydlidar.py` → the new tests FAIL (KeyError 'points').
- [ ] **Step 3: Implement.** In `snapshot()`, when `self.kind == "usb_lidar"` and `reading.safety_ranges` is not None, add `tel["points"] = [[round(deg(a),1), int(r*1000)] ...]`. Add `"rate_hz": round(b.rate_hz, 1)` to the `lidar` dict. In the backend's `_read_loop`, set `rate_hz` as an exponential moving average (alpha 0.2) of 1/dt between revolutions.
- [ ] **Step 4: Run** `python -m pytest -q tests/test_ydlidar.py` → PASS.

### Task 2: LiDAR layout in the studio

**Files:**
- Create: `studio/src/components/hardware/LidarView.tsx`
- Create: `studio/src/components/hardware/LidarSidePanel.tsx`
- Modify: `studio/src/pages/HardwareBridge.tsx` (switch layout on `sensorOnly`; remove the old preview overlay, which only `sensor_only` used, from `ScanView`)
- Modify: `studio/src/lib/types.ts` (`telemetry.points?: [number, number][]`, `lidar.rate_hz`)

**Interfaces:**
- Consumes: Task 1's `points`, `lidar.rate_hz`; the existing `telemetry.sensor` (24 beams), `requested`, `executed`, `safety`, `goal`, `mode`, `limits.stop_distance`; `api.hardware.deploy/stop/disconnect`.
- Produces: `LidarView({ hw, frozen }: { hw: HardwareSnapshot; frozen: boolean })` and `LidarSidePanel({ hw, frozen, setFrozen })`.

- [ ] **Step 1: LidarView.** A canvas sized to its container (ResizeObserver, devicePixelRatio). Forward = up, left = left (x = -sin(a)·r, y = -cos(a)·r).
  - Draw the range rings with labels; the 4 m default zoom puts rings at 1 m.
  - Draw a front tick, the robot circle (0.15 m), and the stop ring (0.15 + `stop_distance`).
  - Draw the points coloured by distance (near red `#f0524f` → far blue `#5b8def` across the zoom range), with the previous 3 scans at decreasing alpha.
  - Optional 24-beam overlay; nearest-point label; goal marker clamped to the view edge; the policy arrow (executed solid green, requested dashed grey when it differs).
  - Zoom: preset buttons for 1/2/4/8 m and the mouse wheel (×1.25 per step, clamped 0.5–8 m).
  - Hover readout: the angle and distance under the cursor.
  - When frozen, it stops taking new points but still redraws the overlays.
  - With 0 points, show the centred text "no returns".
- [ ] **Step 2: LidarSidePanel.**
  - Header: "USB LiDAR · {port}", with Disconnect.
  - Stats via KeyValue: scan rate (Hz), points per scan, nearest (m @ °), front (m, ±10°), valid beams.
  - Freeze toggle.
  - Policy preview: goal x/y (default 2/0), Preview/Stop, and the "Would drive: …" line using `describeCmd`.
  - The note that nothing can move.
- [ ] **Step 3: Switch the layout.** In `HardwareBridge`, when `sensorOnly`, render a grid `[minmax(0,1fr)_320px]` with `LidarView` (height `calc(100vh - 140px)`, min 480px) and `LidarSidePanel`, in place of the connection section and the three columns. The hardware-mode banner is hidden in this mode.
- [ ] **Step 4: Verify.** Run `cd studio && npx tsc --noEmit -p . && npm run build`: no errors. Run `python -m pytest -q`: all pass. Start the studio, connect the USB LiDAR, start the preview, and take a headless Edge screenshot (onboarding flag set through a temporary page in dist, deleted afterwards). Check by eye: dots visible, zoom, the robot circle, the arrow, and the stats all filled.
