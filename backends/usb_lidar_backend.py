"""UsbLidarBackend: a YDLIDAR X2 plugged straight into this laptop, no robot.

Sensor only: there are no motors, so send_command() goes nowhere and the pose stays at the origin,
facing +x. The studio uses it to show the real scan and to PREVIEW what the policy and the safety
layer would do with it, before the robot is built. Scans are processed exactly like the ones the
ESP32 sends over Wi-Fi (same 360 one-degree bins, same robot_profile.yaml sensor settings).

Because this sensor never moves, each revolution is cleaned (specks and edge ghosts removed) and
steadied over recent revolutions before use (sensors/ydlidar.py: clean_scan, ScanSmoother).
"""
import threading
import time

import numpy as np

from backends.base import RobotBackend
from backends.wifi_backend import reading_from_bins
from navigation.actions import STOP
from sensors import ydlidar
from sensors.types import Pose, beam_angles

SCAN_TIMEOUT = 1.0     # s without a full revolution -> not connected


class UsbLidarBackend(RobotBackend):
    name = "usb_lidar"

    def __init__(self, profile, sensor_cfg, port=None):
        self.profile = profile
        self.port = port
        self.target_angles = beam_angles(sensor_cfg.num_beams, sensor_cfg.fov_deg)
        self.max_range = sensor_cfg.max_range
        self._lock = threading.Lock()
        self._ser = None
        self._thread = None
        self._running = False
        self._scan = None
        self._scan_time = 0.0
        self._points = []                 # latest raw revolution: [(deg clockwise, m)], for the studio view
        self.scan_count = 0
        self.points_per_scan = 0
        self.rate_hz = 0.0                # scans per second, smoothed
        self.last_cmd = STOP
        self.error = None

    def connect(self, timeout=3.0):
        import serial
        self.port = self.port or ydlidar.find_port()
        if not self.port:
            raise RuntimeError("No USB serial port found - plug in the LiDAR's USB board "
                               "(Device Manager > Ports should show 'Silicon Labs CP210x')")
        try:
            self._ser = serial.Serial(self.port, ydlidar.BAUD, timeout=0.2)
        except serial.SerialException as e:
            raise RuntimeError(f"Cannot open {self.port}: {e}. Close any other program using the LiDAR "
                               "(e.g. scripts/lidar_test.py) and try again.")
        self._running = True
        self._thread = threading.Thread(target=self._read_loop, name="usb-lidar", daemon=True)
        self._thread.start()
        deadline = time.time() + timeout
        while time.time() < deadline and self._scan is None:
            time.sleep(0.05)
        if self._scan is None:
            self.disconnect()
            raise RuntimeError(f"No scans from {self.port} within {timeout:.0f} s - is the LiDAR spinning?")

    def disconnect(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser, self._thread = None, None

    def _read_loop(self):
        parser = ydlidar.X2Parser()
        smoother = ydlidar.ScanSmoother()
        last = None
        try:
            while self._running:
                try:
                    chunk = self._ser.read(512)
                except Exception as e:          # cable pulled
                    self.error = f"LiDAR serial port lost: {e}"
                    break
                for scan in parser.feed(chunk):
                    scan = smoother.update(ydlidar.clean_scan(scan))
                    now = time.monotonic()
                    bins = np.array(ydlidar.to_ccw_bins_mm(scan), dtype=np.float64)
                    reading = reading_from_bins(bins, self.profile.sensor, self.target_angles, self.max_range, now)
                    with self._lock:
                        if last is not None and now > last:
                            hz = 1.0 / (now - last)
                            self.rate_hz = hz if self.rate_hz == 0 else 0.8 * self.rate_hz + 0.2 * hz
                        last = now
                        self._scan, self._scan_time, self._points = reading, now, scan
                        self.scan_count += 1
                        self.points_per_scan = len(scan)
        finally:                                # never leave the COM port open (Windows refuses to reopen it)
            self._running = False
            try:
                self._ser.close()
            except Exception:
                pass

    # ---------- RobotBackend interface ----------
    def is_connected(self):
        return self._running and self._scan is not None and time.monotonic() - self._scan_time < SCAN_TIMEOUT

    def read_points(self):
        """Latest raw revolution [(deg clockwise, m)] and its scan number, read together."""
        with self._lock:
            return list(self._points), self.scan_count

    def read_sensors(self):
        with self._lock:
            return self._scan

    def get_pose(self):
        return Pose(0.0, 0.0, 0.0, time.monotonic())     # it never moves

    def send_command(self, cmd):
        self.last_cmd = cmd                                # no motors: recorded for display only

    def stop(self):
        self.last_cmd = STOP

    def wait(self, dt):
        pass                                               # the bridge loop paces itself

    def now(self):
        return time.monotonic()
