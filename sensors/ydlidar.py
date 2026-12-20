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
