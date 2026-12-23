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
      * ghost  - "mixed pixels" at an object's edge: one or two points part-way across a range jump,
                 with a flat surface on both sides of it
      * orphan - a point with no other return within NEIGHBOUR_DEG on either side

    scan: [(angle_deg, m)] in any order. Returns the kept points sorted by angle.
    """
    pts = sorted(scan)
    n = len(pts)
    if n < 2:
        return []

    def nb(i, step):
        """Range of the point `step` places away, if it is close enough in angle to be a neighbour."""
        j = (i + step) % n
        if j == i or abs(step) >= n:
            return None
        gap = (pts[j][0] - pts[i][0]) * (1 if step > 0 else -1) % 360.0
        return pts[j][1] if gap <= NEIGHBOUR_DEG * abs(step) else None

    drop = set()
    for i, (a, d) in enumerate(pts):
        dl, dr = nb(i, -1), nb(i, 1)
        if dl is None and dr is None:
            drop.add(i)                                          # orphan
        elif dl is not None and dr is not None and abs(d - dl) > _tol(d) and abs(d - dr) > _tol(d) \
                and abs(dl - dr) <= _tol(min(dl, dr)):
            drop.add(i)                                          # speck on a continuous surface
        for run in (1, 2):                                       # edge ghosts: points i .. i+run-1
            lo, hi = nb(i, -1), nb(i, run)
            lo2, hi2 = nb(i, -2), nb(i, run + 1)
            if None in (lo, hi, lo2, hi2):
                continue
            ds = [nb(i, k) if k else d for k in range(run)]
            if None in ds:
                continue
            jump = hi - lo
            if abs(jump) <= 2 * _tol(min(lo, hi)):
                continue
            inside = all(min(lo, hi) < x < max(lo, hi) and abs(x - lo) > _tol(x) and abs(x - hi) > _tol(x) for x in ds)
            ordered = all((ds[k + 1] - ds[k]) * jump > 0 for k in range(run - 1))
            flat = abs(lo - lo2) < 0.4 * abs(jump) / (run + 1) and abs(hi2 - hi) < 0.4 * abs(jump) / (run + 1)
            if inside and ordered and flat:
                drop.update((i + k) % n for k in range(run))
    return [p for i, p in enumerate(pts) if i not in drop]


class ScanSmoother:
    """Removes one-scan ghosts and steadies the X2's range jitter, for a sensor that is NOT moving
    (the USB LiDAR on the desk).

    Each return is matched to the nearest return of the previous revolution within MATCH_DEG (the X2
    samples at different angles every turn, so exact angle bins rarely line up):
      * it agrees in range  -> confirmed; its range is averaged with the history (cuts jitter)
      * it does not agree   -> a candidate, NOT shown yet; if the next revolution agrees with it, it
                               is confirmed at once (no averaging lag for things that really moved)
    A direction with no return this revolution is simply gone: nothing old lingers on screen.
    """

    MATCH_DEG = 1.5

    def __init__(self, alpha=0.25):
        self.alpha = alpha
        self.prev = []          # previous revolution, sorted by angle: (angle, smoothed m, confirmed)

    def reset(self):
        self.prev = []

    def _match(self, a, d):
        """Nearest-in-angle previous return within MATCH_DEG whose range agrees with d, or None."""
        import bisect
        prev = self.prev
        if not prev:
            return None
        angles = self._angles
        best, best_gap = None, self.MATCH_DEG + 1e-9
        for base in (a - 360.0, a, a + 360.0):                  # wrap-around near 0/360 deg
            lo = bisect.bisect_left(angles, base - self.MATCH_DEG)
            hi = bisect.bisect_right(angles, base + self.MATCH_DEG)
            for j in range(lo, hi):
                gap = abs(angles[j] - base)
                if gap < best_gap and abs(prev[j][1] - d) <= max(0.04, 0.02 * d):
                    best, best_gap = prev[j], gap
        return best

    def update(self, scan):
        self._angles = [p[0] for p in self.prev]
        cur = []
        for a, d in sorted(scan):
            m = self._match(a, d)
            if m is None:
                cur.append((a, d, False))                        # new or moved: wait for a second look
            elif m[2]:
                cur.append((a, m[1] + self.alpha * (d - m[1]), True))
            else:
                cur.append((a, (m[1] + d) / 2.0, True))          # candidate confirmed: no lag
        self.prev = cur
        return [(a, d) for a, d, ok in cur if ok]
