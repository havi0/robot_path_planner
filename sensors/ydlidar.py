"""YDLIDAR X2 / X2L serial protocol (115200 baud; the sensor streams as soon as it has power).

Same packet handling as the ESP32 firmware (firmware/esp32_robot/src/main.cpp), so a scan read over
USB on the laptop looks like the scan the robot sends over Wi-Fi.
"""
import math

BAUD = 115200
MIN_MM = 100    # the X2 cannot measure closer; tiny values are noise
MAX_MM = 8000


def find_port():
    """First USB serial port (the LiDAR's CP2102 adapter board), or None."""
    from serial.tools import list_ports
    usb = [p for p in list_ports.comports() if p.vid is not None]   # skip built-in COM1
    return usb[0].device if usb else None


class X2Parser:
    """Feed raw bytes; get back finished revolutions as lists of (angle_deg_clockwise, distance_m)."""

    def __init__(self):
        self.buf = bytearray()
        self.scan = []
        self.started = False      # seen a revolution start yet

    def feed(self, data):
        self.buf += data
        done = []
        buf = self.buf
        while True:
            i = buf.find(b"\xaa\x55")
            if i < 0:
                del buf[:-1]
                break
            if len(buf) < i + 10:
                del buf[:i]
                break
            ct, lsn = buf[i + 2], buf[i + 3]
            need = 10 + 2 * lsn
            if len(buf) < i + need:
                del buf[:i]
                break
            pkt = bytes(buf[i:i + need])
            del buf[:i + need]

            fsa = pkt[4] | pkt[5] << 8
            lsa = pkt[6] | pkt[7] << 8
            cs = pkt[8] | pkt[9] << 8
            x = 0x55AA ^ (ct | lsn << 8) ^ fsa ^ lsa
            samples = [pkt[10 + 2 * k] | pkt[11 + 2 * k] << 8 for k in range(lsn)]
            for s in samples:
                x ^= s
            if x != cs:
                continue  # corrupted packet

            if ct & 1:  # start of a new revolution
                if self.started:            # emit even an EMPTY one: a covered sensor is not a dead link
                    done.append(self.scan)
                self.started = True
                self.scan = []
                continue

            a0 = (fsa >> 1) / 64.0
            a1 = (lsa >> 1) / 64.0
            diff = (a1 - a0) % 360.0
            for k, s in enumerate(samples):
                d = s / 4.0
                if d < MIN_MM or d > MAX_MM:
                    continue
                corr = math.degrees(math.atan(21.8 * (155.3 - d) / (155.3 * d)))
                ang = (a0 + (diff * k / (lsn - 1) if lsn > 1 else 0) + corr) % 360.0
                self.scan.append((ang, d / 1000.0))
        return done


def to_ccw_bins_mm(scan, bins=360):
    """Closest return per bin, counter-clockwise from the front, in mm (0 = no return).
    This is exactly what the firmware sends in its telemetry."""
    out = [0] * bins
    for cw, d in scan:
        b = int(((720.0 - cw) % 360.0) * bins / 360.0) % bins
        mm = int(d * 1000)
        if out[b] == 0 or mm < out[b]:
            out[b] = mm
    return out


# ---------- accuracy: clean one revolution, then steady it over time ----------
NEIGHBOUR_DEG = 4.0       # the X2 gives a point about every 2 deg; farther apart = not neighbours


def _tol(d):
    """How far two returns on one surface may differ (m): X2 noise grows with range."""
    return max(0.05, 0.04 * d)


def clean_scan(scan):
    """Drop returns that cannot be real, keep everything else (including walls seen at a shallow
    angle, where neighbouring points legitimately jump in range):

      * speck  - one point that disagrees with both neighbours while they agree with each other
      * ghost  - a "mixed pixel" at an object's edge: a lone point part-way across a range jump,
                 with a flat surface on both sides of it
      * orphan - a point with no other return within NEIGHBOUR_DEG on either side

    scan: [(angle_deg, m)] in any order. Returns the kept points sorted by angle.
    """
    pts = sorted(scan)
    n = len(pts)
    if n < 2:
        return []

    def nb(i, step):
        j = (i + step) % n
        gap = (pts[j][0] - pts[i][0]) * (1 if step > 0 else -1) % 360.0
        return pts[j][1] if j != i and gap <= NEIGHBOUR_DEG * abs(step) else None

    out = []
    for i, (a, d) in enumerate(pts):
        dl, dr = nb(i, -1), nb(i, 1)
        if dl is None and dr is None:
            continue                                            # orphan
        if dl is not None and dr is not None:
            off_l, off_r = abs(d - dl) > _tol(d), abs(d - dr) > _tol(d)
            if off_l and off_r:
                if abs(dl - dr) <= _tol(min(dl, dr)):
                    continue                                    # speck on a continuous surface
                dll, drr = nb(i, -2), nb(i, 2)
                between = min(dl, dr) < d < max(dl, dr)
                flat_l = dll is not None and abs(dl - dll) < 0.5 * abs(d - dl)
                flat_r = drr is not None and abs(drr - dr) < 0.5 * abs(dr - d)
                if between and flat_l and flat_r:
                    continue                                    # edge ghost
        out.append((a, d))
    return out


class ScanSmoother:
    """Averages each direction over recent revolutions to cut the X2's range jitter, for a sensor
    that is NOT moving (the USB LiDAR on the desk). A change bigger than the noise is taken at once,
    so people and other moving things are never smeared or delayed.

    Directions are 0.5 deg bins. A bin with no return this revolution is shown once more (fills
    single-scan flicker) and dropped after the second miss.
    """

    def __init__(self, alpha=0.25, bin_deg=0.5):
        self.alpha, self.bin_deg = alpha, bin_deg
        self.nbins = int(round(360.0 / bin_deg))
        self.state = {}                                         # bin -> [angle, m, misses]

    def reset(self):
        self.state.clear()

    def update(self, scan):
        latest = {}
        for a, d in scan:                                       # closest return per bin
            k = int(round(a / self.bin_deg)) % self.nbins
            if k not in latest or d < latest[k][1]:
                latest[k] = (a, d)
        for k, s in list(self.state.items()):
            if k not in latest:
                s[2] += 1
                if s[2] >= 2:
                    del self.state[k]
        for k, (a, d) in latest.items():
            s = self.state.get(k)
            if s is not None and abs(d - s[1]) <= max(0.04, 0.02 * d):
                s[0], s[1], s[2] = a, s[1] + self.alpha * (d - s[1]), 0
            else:
                self.state[k] = [a, d, 0]                       # new, or a real change: no lag
        return sorted((s[0], s[1]) for s in self.state.values())
