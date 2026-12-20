# LiDAR view for USB LiDAR mode (NEXUS Hardware page) - short design

**Why:** the user tests the new YDLIDAR X2 in NEXUS and wants the scanning screen to look and work
better, to show it off and to check the sensor. Today it is one small panel that draws only the
24 policy beams as thin lines, with a fixed 3 m range. Most of the page is robot controls that do
nothing without motors.

**Goals**
- When the USB LiDAR is connected, the Hardware page switches to a LiDAR layout: a large scan view and
  a slim side panel.
- The scan view shows **every raw point** as a dot, coloured by distance (red near to blue far), with
  points from the last few scans fading out.
- Zoom presets for 1, 2, 4 and 8 m plus mouse-wheel zoom. Range rings carry labels.
- The robot's 15 cm outline, the safety stop ring and a front marker are drawn in.
- Toggle: show the 24 beams the model sees on top of the dots.
- Hovering shows the angle and distance at the cursor. The nearest object gets a label.
- Freeze button: holds the current scan still.
- Side panel: scan rate, points per scan, nearest object (distance and angle), front distance,
  valid beams. It also holds the policy preview: goal x/y, Start/Stop, and "Would drive: ..." with
  the arrow drawn in the scan view.
- Arm, manual drive, command limits, safety mode and robot profile panels are hidden in this mode.

**Non-goals:** no change to ROS 2 or loopback mode, the matplotlib test script, or the firmware.
Nothing is recorded or saved.

**Anti-goals:** the view must not slow NEXUS down, so keep the snapshot payload small and the
drawing on a canvas. Nothing in this mode may be able to drive motors.

**Constraints:** the snapshot is polled over the existing live channel. The raw points are already
in the backend as the dense scan used by the safety layer (`SensorReading.safety_ranges/angles`).
Send them rounded (mm and 0.1 degree), only for usb_lidar.

**Approaches considered**
1. *Canvas 2D view inside the existing page, swapped in when `sensor_only` is set* - chosen: no new
   route, reuses the live state and the preview API, and a canvas easily handles about 450 points at
   10 Hz.
2. SVG with one element per point - simpler, but slow with fading history and hover hit-testing.
3. A separate /lidar page - duplicates the connect and preview logic. The user asked to improve this
   screen.

**Decided (my calls, approved by the user):** layout and features as listed above, red-to-blue
colouring, 4 m default zoom, fading over the last 4 scans.

**Left to the builder:** exact colours and spacing (match the NEXUS dark theme), and the stats
refresh rate.
