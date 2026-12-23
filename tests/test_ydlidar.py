import struct

from sensors.ydlidar import X2Parser, to_ccw_bins_mm


def packet(ct, start_deg, end_deg, dists_mm):
    lsn = len(dists_mm)
    fsa = (int(start_deg * 64) << 1) | 1
    lsa = (int(end_deg * 64) << 1) | 1
    samples = [d * 4 for d in dists_mm]
    cs = 0x55AA ^ (ct | lsn << 8) ^ fsa ^ lsa
    for s in samples:
        cs ^= s
    return b"\xaa\x55" + bytes([ct, lsn]) + struct.pack("<HHH", fsa, lsa, cs) + struct.pack(f"<{lsn}H", *samples)


def test_parser_yields_revolution_and_drops_noise_and_bad_packets():
    p = X2Parser()
    data = packet(1, 0, 0, [0])                       # revolution start
    data += packet(0, 10, 12, [1000, 50, 2000])       # 50 mm is below the X2's range -> dropped
    bad = bytearray(packet(0, 20, 22, [500, 500, 500]))
    bad[-1] ^= 0xFF                                   # corrupted checksum -> dropped
    data += bytes(bad) + packet(1, 0, 0, [0])         # next revolution start finishes the first one
    # feed in odd-sized pieces, like serial reads
    scans = []
    for i in range(0, len(data), 7):
        scans += p.feed(data[i:i + 7])
    assert len(scans) == 1
    dists = [round(d, 3) for _, d in scans[0]]
    assert dists == [1.0, 2.0]


def test_bins_are_counter_clockwise_and_keep_closest():
    bins = to_ccw_bins_mm([(359.8, 1.0), (359.6, 0.5), (90.0, 2.0)])   # 359.6 cw = 0.4 left; 90 cw = right side
    assert bins[0] == 500
    assert bins[270] == 2000
    assert sum(1 for b in bins if b) == 2


# ---------------------------------------------------------------- studio: USB LiDAR preview
import os                                                     # noqa: E402
import time                                                   # noqa: E402

import numpy as np                                            # noqa: E402
import pytest                                                 # noqa: E402

MODEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models", "dqn.pt")


class _Events:
    def emit(self, *a, **k):
        pass


def _preview_bridge(bins):
    from backends.usb_lidar_backend import UsbLidarBackend
    from backends.wifi_backend import reading_from_bins
    from config import load_config, load_robot_profile
    from server import hardware_service as hs
    from server.models import ModelRegistry

    cfg, prof = load_config(), load_robot_profile()

    class FakeLidar(UsbLidarBackend):            # no serial port: a fixed scan
        def read_sensors(self):
            return reading_from_bins(np.array(bins, float), prof.sensor, self.target_angles, self.max_range,
                                     time.monotonic())

        def is_connected(self):
            return True

    br = hs.HardwareBridge(cfg, prof, ModelRegistry(MODEL, MODEL.replace("dqn.pt", "qlearning.pt")), _Events(),
                           {"operating_mode": "simulation"})
    fake = FakeLidar(prof, cfg.sensor)
    br.backend, br.drive, br.kind, br.status = fake, hs._PacedOutside(fake, cfg.robot.control_dt), "usb_lidar", "connected"
    return br, cfg


@pytest.mark.skipif(not os.path.exists(MODEL), reason="bundled DQN model missing")
def test_usb_lidar_preview_runs_policy_without_arming_and_never_drives():
    from server.hardware_service import HardwareError
    br, cfg = _preview_bridge([3000] * 360)              # open space all round
    with pytest.raises(HardwareError):
        br.arm("ARM")                                    # no motors: arming refused
    with pytest.raises(HardwareError):
        br.manual(0.1, 0.0)
    br.deploy(None)                                      # preview, default goal 2 m ahead; works in simulation mode
    for _ in range(20):                                  # > recovery window: the stuck detector must not take over
        br._tick(cfg.robot.control_dt)
    assert br.last_decision.requested.v > 0              # open space, goal ahead -> forward
    assert br.snapshot()["sensor_only"] is True


def _bins(**kv):
    b = [0] * 360
    for k, v in kv.items():
        b[int(k[1:])] = v
    return b


@pytest.mark.skipif(not os.path.exists(MODEL), reason="bundled DQN model missing")
def test_usb_lidar_snapshot_has_raw_points():
    br, _ = _preview_bridge(_bins(b0=1000, b90=500))
    br.backend._points = [(0.0, 1.0), (270.0, 0.5)]      # raw revolution: cw degrees, metres (270 cw = 90 left)
    snap = br.snapshot()
    pts = snap["telemetry"]["points"]
    assert len(pts) == 2
    by_dist = {mm: deg for deg, mm in pts}
    assert abs(by_dist[1000] - 0.0) <= 1 and abs(by_dist[500] - 90.0) <= 1
    assert snap["lidar"]["rate_hz"] >= 0


@pytest.mark.skipif(not os.path.exists(MODEL), reason="bundled DQN model missing")
def test_usb_lidar_snapshot_empty_scan():
    br, _ = _preview_bridge([0] * 360)
    assert br.snapshot()["telemetry"]["points"] == []


# ---------------------------------------------------------------- review fixes
def test_parser_emits_empty_revolutions():
    """A covered sensor gives revolutions with no valid points; they must still arrive (not look like a dead link)."""
    p = X2Parser()
    scans = p.feed(packet(1, 0, 0, [0]) + packet(0, 10, 12, [50, 60]) + packet(1, 0, 0, [0]) + packet(1, 0, 0, [0]))
    assert scans == [[], []]


@pytest.mark.skipif(not os.path.exists(MODEL), reason="bundled DQN model missing")
def test_usb_lidar_points_are_raw_not_capped_at_policy_range():
    br, _ = _preview_bridge([0] * 360)
    with br.backend._lock:
        br.backend._points, br.backend.scan_count = [(45.0, 5.0), (300.0, 0.4)], 7    # cw degrees, metres
    snap = br.snapshot()
    pts = sorted(snap["telemetry"]["points"], key=lambda p: p[1])
    assert pts == [[60.0, 400], [-45.0, 5000]]          # CCW from front, -180..180; 5 m kept (policy range is 3 m)
    assert snap["lidar"]["scans"] == 7


def test_reconnect_after_unplug_closes_the_old_backend(monkeypatch):
    from config import load_config, load_robot_profile
    from server import hardware_service as hs

    class Old:
        closed = False
        def disconnect(self):
            Old.closed = True

    class New:
        port = "COM11"
        def __init__(self, *a, **k):
            pass
        def connect(self):
            pass

    monkeypatch.setattr(hs, "UsbLidarBackend", New)
    br = hs.HardwareBridge(load_config(), load_robot_profile(), {}, _Events(), {"operating_mode": "simulation"})
    br.backend, br.kind, br.status = Old(), "usb_lidar", "error"          # link lost after the cable was pulled
    br.connect("usb_lidar")
    assert Old.closed and isinstance(br.backend, New) and br.status == "connected"


def test_read_loop_closes_port_when_cable_pulled():
    from backends.usb_lidar_backend import UsbLidarBackend
    from config import load_config, load_robot_profile

    class Ser:
        closed = False
        def read(self, n):
            raise OSError("device gone")
        def close(self):
            Ser.closed = True

    b = UsbLidarBackend(load_robot_profile(), load_config().sensor)
    b._ser, b._running = Ser(), True
    b._read_loop()
    assert Ser.closed and not b._running and "device gone" in b.error


# ---------- scan cleaning + smoothing (USB LiDAR accuracy) ----------
def _ring(d=1.0, step=1.0):
    return [(k * step, d) for k in range(int(360 / step))]


def test_clean_scan_drops_isolated_speckle_but_keeps_surfaces():
    from sensors.ydlidar import clean_scan
    scan = _ring(2.0)
    scan[100] = (100.0, 0.5)                       # lone speck in front of a wall
    out = clean_scan(scan)
    assert all(abs(d - 2.0) < 1e-9 for a, d in out)
    assert len(out) == 359


def test_clean_scan_keeps_a_small_real_object():
    from sensors.ydlidar import clean_scan
    scan = _ring(2.0)
    for k in (100, 101, 102):                      # a chair leg: three neighbouring returns agree
        scan[k] = (float(k), 0.8)
    out = dict(clean_scan(scan))
    assert all(abs(out[float(k)] - 0.8) < 1e-9 for k in (100, 101, 102))


def test_clean_scan_drops_edge_ghost_between_object_and_wall():
    from sensors.ydlidar import clean_scan
    scan = _ring(3.0)
    for k in range(90, 100):
        scan[k] = (float(k), 1.0)                  # object
    scan[100] = (100.0, 2.0)                       # mixed-pixel ghost halfway to the wall
    out = dict(clean_scan(scan))
    assert 100.0 not in out
    assert 99.0 in out and 101.0 in out


def test_clean_scan_handles_tiny_and_empty_scans():
    from sensors.ydlidar import clean_scan
    assert clean_scan([]) == []
    assert clean_scan([(10.0, 1.0)]) == []         # a single point has no neighbour to agree with


def test_smoother_averages_jitter_on_a_still_wall():
    import random
    from sensors.ydlidar import ScanSmoother
    rnd = random.Random(1)
    sm = ScanSmoother()
    for _ in range(20):
        out = sm.update([(a, 2.0 + rnd.uniform(-0.02, 0.02)) for a, _ in _ring()])
    errs = [abs(d - 2.0) for _, d in out]
    assert max(errs) < 0.015 and sum(errs) / len(errs) < 0.007


def test_smoother_shows_a_moved_object_after_two_agreeing_scans():
    from sensors.ydlidar import ScanSmoother
    sm = ScanSmoother()
    for _ in range(5):
        sm.update(_ring(2.0))
    moved = [(a, 0.7 if a == 50.0 else 2.0) for a, _ in _ring()]
    first = dict(sm.update(moved))
    assert 50.0 not in first or abs(first[50.0] - 2.0) > 0.5   # not yet confirmed: no half-way smear either
    out = dict(sm.update(moved))
    assert abs(out[50.0] - 0.7) < 1e-9                         # confirmed one scan later, no averaging lag


def test_smoother_never_shows_a_one_scan_ghost():
    from sensors.ydlidar import ScanSmoother
    sm = ScanSmoother()
    for _ in range(3):
        sm.update(_ring(2.0))
    out = dict(sm.update([(a, 0.4 if a == 120.0 else 2.0) for a, _ in _ring()]))
    assert 120.0 not in out
    out = dict(sm.update(_ring(2.0)))
    assert abs(out[120.0] - 2.0) < 0.05                        # the wall is back, the ghost never appeared


def test_smoother_new_points_need_confirmation():
    from sensors.ydlidar import ScanSmoother
    sm = ScanSmoother()
    assert sm.update(_ring(2.0)) == []                         # first revolution: nothing confirmed yet
    assert len(sm.update(_ring(2.0))) == 360


def test_smoother_drops_directions_that_stop_returning_at_once():
    from sensors.ydlidar import ScanSmoother
    sm = ScanSmoother()
    sm.update(_ring(2.0)); sm.update(_ring(2.0))
    out = dict(sm.update([p for p in _ring(2.0) if p[0] != 10.0]))
    assert 10.0 not in out                                     # no lingering ghost of an old reading


def test_clean_scan_keeps_a_wall_seen_at_a_shallow_angle():
    import math
    from sensors.ydlidar import clean_scan
    # wall 1 m away, sampled every 2 deg out to 80 deg off its normal: ranges jump fast near the end
    scan = [(float(t), 1.0 / math.cos(math.radians(t))) for t in range(0, 82, 2)]
    assert len(clean_scan(scan)) == len(scan)


def test_clean_scan_drops_a_two_point_edge_ghost():
    from sensors.ydlidar import clean_scan
    scan = _ring(3.0)
    for k in range(80, 100):
        scan[k] = (float(k), 1.0)                  # object
    scan[100] = (100.0, 1.7)                       # two mixed-pixel ghosts across the jump
    scan[101] = (101.0, 2.4)
    out = dict(clean_scan(scan))
    assert 100.0 not in out and 101.0 not in out
    assert 99.0 in out and 102.0 in out


def test_usb_lidar_view_shows_only_the_current_scan():
    import re, pathlib
    src = pathlib.Path(__file__).resolve().parents[1].joinpath("studio/src/components/hardware/LidarView.tsx").read_text(encoding="utf-8")
    assert re.search(r"const HISTORY = 1\b", src)              # no fading copies of older scans
