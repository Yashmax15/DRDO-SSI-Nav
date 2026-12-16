"""Bench test for the mic board, no robot driving needed. Put the speaker (white noise) about 1 m to the RIGHT of the
array, roughly at 90 degrees to its front, then:

    python check_mics.py 192.168.137.50          # the ESP32's IP (or botconsole.local)

It measures, asks you to turn the array 180 degrees in place (speaker stays), and measures again. At 90/270 degrees the
front and rear mics hear the sound together; what is left over is the offset between the two I2S buses. A speaker that
is a bit off 90 degrees adds a delay of opposite sign in the two positions, so averaging them cancels it.
Expected bearings: about 90 first, then about 270 (the other way round = left/right channels swapped).
"""
import sys
import time

import numpy as np

import doa
import mic_link
from app.gcc_phat import gcc_phat

RATE = 44100
OK_US = 11.0          # half a sample


def measure(arrays, rate):
    """(bus B minus bus A offset in us, bearing in deg)"""
    a = {c: v - np.mean(v) for c, v in arrays.items()}
    pairs = ((3, 0), (2, 1))                     # RL vs FL, RR vs FR
    offset = np.mean([gcc_phat(a[r], a[f], rate, max_tau=10e-3)[0] for r, f in pairs])
    return float(offset) * 1e6, doa.estimate_deg(a, rate)


def mean_deg(bearings):
    ang = np.radians(bearings)
    return float(np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360)


def verdict(first, second):
    """first / second: lists of (offset_us, bearing_deg) before and after turning the array."""
    offset = float(np.mean([np.median([o for o, _ in s]) for s in (first, second)]))
    spread = max(np.ptp([o for o, _ in s]) for s in (first, second))
    lines = [f"bus offset: {offset:+.0f} us (scatter {spread:.0f} us)"]
    sync = abs(offset) <= OK_US and spread <= 2 * OK_US
    lines.append("SYNC OK" if sync else "SYNC PROBLEM: the two I2S buses are not aligned; do not trust bearings yet")
    for expected, s in ((90, first), (270, second)):
        got = mean_deg([b for _, b in s])
        lines.append(f"bearing: {got:.0f} deg (expected about {expected})")
        if abs((got - expected + 180) % 360 - 180) > 25:
            lines.append("BEARING WRONG: check speaker position and channel order (FL, FR, RR, RL)")
    return "\n".join(lines)


def session(host, n=6):
    out = []
    for i in range(n):
        arrays, rate = mic_link.record(host, RATE, 0.6)
        off, ang = measure(arrays, rate)
        out.append((off, ang))
        print(f"#{i + 1}: {len(arrays[0]) / rate:.2f} s, front-rear delay {off:+6.0f} us, bearing {ang:5.1f}")
        time.sleep(0.5)
    return out


if __name__ == "__main__":
    host = sys.argv[1] if len(sys.argv) > 1 else "botconsole.local"
    first = session(host)
    input("Turn the array 180 degrees in place (leave the speaker), then press Enter ")
    second = session(host)
    print(verdict(first, second))
