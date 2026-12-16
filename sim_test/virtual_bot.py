"""A pretend robot + mic board on this computer, to try robot_console.py with no hardware:

    python sim_test/virtual_bot.py                                      # terminal 1
    python robot_console.py --pico 127.0.0.1 --esp 127.0.0.1            # terminal 2, then press N

The real Pico file runs here (its own UDP/TCP code, in real time) in the simulated room; the mic board answers on
port 8888 like the firmware, with audio computed from where the pretend robot is.
"""
import argparse
import json
import math
import socket
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]
import sil                                             # noqa: E402
import gcc_phat_6pair_sim as sim                       # noqa: E402
from app import protocol as P                          # noqa: E402
from app.gcc_phat import MIC_POSITIONS_M               # noqa: E402


def frame(kind, payload):
    return bytes([kind]) + struct.pack("<H", len(payload)) + payload


class MicBoard:
    def __init__(self, world):
        self.world = world
        self.server = socket.create_server(("0.0.0.0", P.NET_PORT))
        self.rng = np.random.default_rng(7)

    def run(self):
        while True:
            conn, _ = self.server.accept()
            print("mic board: console connected", flush=True)
            try:
                self.serve(conn)
            except OSError:
                pass
            print("mic board: disconnected", flush=True)

    def audio(self, seconds):
        sim.MIC_POSITIONS_M, sim.CAPTURE_S = MIC_POSITIONS_M, seconds
        ch = sim.record(self.world.p.copy(), 90 - math.degrees(self.world.th), self.world.src, self.rng)
        return {c: np.clip(v * 3000, -32768, 32767).astype("<i2").tobytes() for c, v in ch.items()}

    def serve(self, conn):
        conn.settimeout(0.02)
        buf, rec, live, seq, tele, audio_t = b"", None, None, [0] * 4, 0.0, 0.0
        while True:
            try:
                data = conn.recv(256)
                if not data:
                    return
                buf += data
            except socket.timeout:
                pass
            stop = False
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                words = line.decode().split()
                if not words:
                    continue
                if words[0] == "RECORD":
                    rec = (int(words[1]), time.monotonic())
                elif words[0] == "STOPREC":
                    stop = True
                elif words[0] == "MICSTOP":
                    live = None
                elif words[0] == "MICALL":
                    live = [0, 1, 2, 3]
                elif words[0].startswith("MIC"):
                    live = [int(words[0][3])]
            now = time.monotonic()
            if now - tele > 0.3:
                tele = now
                levels = [int(v) for v in self.rng.uniform(25, 45, 4)]
                conn.sendall(frame(P.FRAME_TELEMETRY, json.dumps({"mics": levels}).encode()))
            if live and now - audio_t > 0.025:
                audio_t = now
                for c in live:
                    pcm = (self.rng.standard_normal(250) * 800).astype("<i2").tobytes()
                    conn.sendall(frame(P.FRAME_AUDIO, bytes([c, seq[c]]) + struct.pack("<H", len(pcm)) + pcm))
                    seq[c] = (seq[c] + 1) % 256
            if rec and (stop or now - rec[1] >= P.RECORD_DURATION_SEC):
                rate = rec[0]
                seconds = min(now - rec[1], 4.0)
                pcm = self.audio(seconds)                       # simulated at 44.1 kHz
                if rate != sim.FS:
                    from scipy.signal import resample_poly
                    pcm = {c: np.clip(resample_poly(np.frombuffer(b, "<i2").astype(float), rate, sim.FS),
                                      -32768, 32767).astype("<i2").tobytes() for c, b in pcm.items()}
                stream = struct.pack("<BI", P.RECORD_META_CHANNEL, rate)
                for c in range(4):
                    stream += struct.pack("<BI", c, len(pcm[c])) + pcm[c]
                stream += struct.pack("<BI", 0xFF, 0)
                conn.settimeout(5)
                for i in range(0, len(stream), 4096):
                    conn.sendall(frame(P.FRAME_RECORDING, stream[i:i + 4096]))
                conn.settimeout(0.02)
                rec = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0, help="which speaker position")
    args = ap.parse_args()
    sil.Clock.us = 0
    world = sil.World(sim.pick_source(args.seed), args.seed)
    pico = sil.load_pico()
    # same sensor emulation as the batch test
    rig = sil.SIL.__new__(sil.SIL)
    rig.world, rig.pico = world, pico
    rig._imu()
    for i, s in enumerate(pico.us_sensors):
        rig._ultrasonic(s, i)
    for _ in range(5):
        pico.sensors_task()
        sil.Clock.us += 20000
    pico.fusion.reset(pico.yaw)
    threading.Thread(target=MicBoard(world).run, daemon=True).start()
    print(f"virtual robot ready (speaker at {world.src.round(2)}): Pico on UDP 1234 / TCP 8080, mic board on 8888",
          flush=True)
    t0, base, last = time.monotonic(), sil.Clock.us, sil.Clock.us
    while True:
        sil.Clock.us = base + int((time.monotonic() - t0) * 1e6)
        dt = min((sil.Clock.us - last) / 1e6, 0.05)
        last = sil.Clock.us
        wheel = {"L": [], "R": []}
        for _n, m, side, d in pico.motors:
            wheel[side].append(d * m.pwm.d / 65535 * (1 if m.in1.v else -1 if m.in2.v else 0))
        vl, vr = (sil.VMAX * float(np.mean(wheel[k])) for k in ("L", "R"))
        world.move(vl, vr, dt)
        tick = 4096 / (2 * math.pi * sil.WHEEL_R)
        sil.I2C.angles[0] += vl * dt * tick
        sil.I2C.angles[1] += vr * dt * tick
        pico.clock_us()
        pico.network_task(True)
        pico.sensors_task()
        pico.ultrasonic_task()
        pico.auto_drive_task()
        pico.command_watchdog()
        pico.motor_task()
        pico.telemetry_task()
        time.sleep(0.005)


if __name__ == "__main__":
    main()
