"""Test a YDLIDAR X2 / X2L plugged into this laptop through its USB adapter board.

    python scripts/lidar_test.py            # find the port, show a live 360-degree plot
    python scripts/lidar_test.py --text     # no window, print a summary every scan
    python scripts/lidar_test.py --port COM5

The X2 starts spinning and streaming as soon as it has power (115200 baud, no start command).
Packet parsing lives in sensors/ydlidar.py (same as the ESP32 firmware). NEXUS can show it too:
Hardware page > USB LiDAR.
"""
import argparse
import math
import sys
import time

import serial
from serial.tools import list_ports

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
from sensors.ydlidar import BAUD, X2Parser  # noqa: E402

def find_port():
    ports = list(list_ports.comports())
    usb = [p for p in ports if p.vid is not None]  # skip built-in COM1
    for p in usb:
        print(f"  found {p.device}: {p.description}")
    if not usb:
        return None
    return usb[0].device


def read_scans(ser):
    """Yield one revolution at a time as a list of (angle_deg, distance_m)."""
    parser = X2Parser()
    start, warned, total = time.time(), False, 0
    while True:
        chunk = ser.read(512)
        total += len(chunk)
        if not warned and time.time() - start > 5 and total < 100:
            warned = True
            print("No data after 5 s. Is the LiDAR spinning? Try another USB port/cable, or check --port.")
        yield from parser.feed(chunk)


def summary(scan, hz):
    if not scan:
        return "empty scan"
    front = [d for a, d in scan if a < 15 or a > 345]
    near = min(scan, key=lambda p: p[1])
    text = f"{hz:4.1f} Hz | {len(scan):3d} points | nearest {near[1]:.2f} m at {near[0]:5.1f} deg"
    return text + (f" | front {min(front):.2f} m" if front else " | front: nothing")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--text", action="store_true")
    args = ap.parse_args()

    port = args.port or find_port()
    if not port:
        sys.exit("No USB serial port found. Plug in the LiDAR's USB board, check Device Manager > Ports, "
                 "and install the CP210x driver if it shows a yellow warning.")
    print(f"Opening {port} at {BAUD} baud ...")
    ser = serial.Serial(port, BAUD, timeout=0.2)

    t0 = time.time()
    got = False
    scans = read_scans(ser)

    if args.text:
        last = time.time()
        for scan in scans:
            now = time.time()
            got = True
            print(summary(scan, 1.0 / max(now - last, 1e-3)))
            last = now
        return

    import matplotlib.pyplot as plt
    plt.ion()
    fig = plt.figure("YDLIDAR X2 test")
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)  # X2 angles go clockwise
    pts = ax.scatter([], [], s=4, c="tab:blue")
    ax.set_rmax(3.0)
    last = time.time()
    for scan in scans:
        if not plt.fignum_exists(fig.number):
            break
        now = time.time()
        if not got:
            print(f"First scan after {now - t0:.1f} s. Close the window to stop.")
            got = True
        pts.set_offsets([(math.radians(a), d) for a, d in scan] or [[float('nan'), float('nan')]])  # empty scan: draw nothing
        ax.set_title(summary(scan, 1.0 / max(now - last, 1e-3)), fontsize=9)
        last = now
        plt.pause(0.001)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
