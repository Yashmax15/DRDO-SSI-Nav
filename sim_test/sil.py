"""Software-in-the-loop test: the REAL Pico file + the REAL laptop file, in a simulated world.

Emulated: motor pins -> skid-steer motion, AS5600 encoders, IMU yaw, 3 ultrasonics (cone ray-cast, no echo at
grazing angles), and the 4-mic audio from gcc_phat_6pair_sim.record(). Time is virtual, so runs are faster than
real life. The Pico's text protocol (checksums, TARGET, events) is exercised both ways.

    python sim_test/sil.py            # one mission, verbose, saves sil_mission.png
    python sim_test/sil.py --n 30     # many missions (same source positions as the sim's `trials`)
"""
import argparse
import builtins
import contextlib
import importlib.util
import io
import math
import os
import struct
import sys
import types
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "sim_test")]
import gcc_phat_6pair_sim as sim                      # noqa: E402
from app.gcc_phat import MIC_POSITIONS_M              # noqa: E402

START_WORLD = (0.5, 0.5)        # robot start in the sim room, facing +X: odometry = world - start
VMAX = 0.45                     # m/s wheel speed at 100 % PWM
TRACK = 0.30                    # effective skid-steer track (m)
BODY_R = 0.11                   # collision radius
SPEAKER = 0.12                  # the source is a small box the ultrasonics can see
WHEEL_R = 0.035


# ------------------------------------------------------------------ fake MicroPython
class Clock:
    us = 0
    on_advance = None

    @classmethod
    def sleep_us(cls, d):
        cls.us += int(d)


def _module(name, **kw):
    m = types.ModuleType(name)
    m.__dict__.update(kw)
    return m


class Pin:
    OUT = IN = PULL_UP = 0
    IRQ_RISING = 1
    IRQ_FALLING = 2

    def __init__(self, n, *a):
        self.v = 1 if n == 0 else 0           # GP0 high = don't halt at boot

    def value(self, v=None):
        if v is None:
            return self.v
        self.v = v

    def high(self):
        self.v = 1

    def low(self):
        self.v = 0

    on, off = high, low

    def irq(self, **kw):
        pass


class PWM:
    def __init__(self, pin):
        self.d = 0

    def freq(self, f):
        pass

    def duty_u16(self, d):
        self.d = d


class I2C:
    angles = {0: 0.0, 1: 0.0}                  # AS5600 ticks per bus

    def __init__(self, bus, **kw):
        self.bus = bus

    def scan(self):
        return [0x4A, 0x36] if self.bus == 1 else [0x36]

    def readfrom_mem(self, dev, reg, n):
        v = int(I2C.angles[self.bus]) % 4096
        return bytes((v >> 8, v & 0xFF))

    def readfrom(self, addr, n):
        return bytes(n)

    def writeto(self, addr, data):
        pass


class WLAN:
    def __init__(self, *a):
        pass

    def __getattr__(self, name):
        return lambda *a, **k: False


def load_pico():
    real_time = sys.modules["time"]
    fakes = dict(
        time=_module("time", sleep=lambda s: Clock.sleep_us(s * 1e6), sleep_us=Clock.sleep_us),
        utime=_module("utime", ticks_ms=lambda: Clock.us // 1000, ticks_us=lambda: Clock.us,
                      ticks_add=lambda a, b: a + b, ticks_diff=lambda a, b: a - b,
                      sleep_ms=lambda ms: Clock.sleep_us(ms * 1000)),
        machine=_module("machine", Pin=Pin, PWM=PWM, I2C=I2C, WDT=None),
        micropython=_module("micropython", const=lambda x: x),
        ustruct=_module("ustruct", unpack_from=struct.unpack_from, pack_into=struct.pack_into),
        network=_module("network", WLAN=WLAN, STA_IF=0, hostname=lambda n: None),
    )
    saved = {k: sys.modules.get(k) for k in fakes}
    sys.modules.update(fakes)
    try:
        spec = importlib.util.spec_from_file_location("pico_sil", ROOT / "pico-final-working.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    assert sys.modules["time"] is real_time
    return mod


def load_laptop():
    try:
        import tkinter                                 # noqa: F401  (the GUI is never opened here)
    except ImportError:
        sys.modules["tkinter"] = _module("tkinter", Entry=type("Entry", (), {}))
    spec = importlib.util.spec_from_file_location("laptop_sil",
                                                  ROOT / "LaptopUI-control-withPlots-ultrasonic-autodrive.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ world
class World:
    def __init__(self, src, seed, mount_yaw=0.0):
        self.src, self.rng = np.array(src, float), np.random.default_rng(seed)
        self.p = np.array(START_WORLD, float)
        self.th = 0.0                                  # rad CCW from +X
        self.mount_yaw = mount_yaw
        self.collisions, self.path, self.trail = 0, 0.0, [self.p.copy()]
        self._hit = False
        boxes = list(sim.OBSTACLES) + [(src[0] - SPEAKER / 2, src[1] - SPEAKER / 2, SPEAKER, SPEAKER)]
        segs = []
        for x, y, w, h in boxes + [(0, 0, sim.ROOM, sim.ROOM)]:
            c = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            segs += [(c[i], c[(i + 1) % 4]) for i in range(4)]
        self.seg_a = np.array([s[0] for s in segs], float)
        self.seg_d = np.array([s[1] for s in segs], float) - self.seg_a
        self.boxes = boxes

    def collides(self, p):
        if np.any(p < BODY_R) or np.any(p > sim.ROOM - BODY_R):
            return True
        for x, y, w, h in self.boxes:
            q = np.clip(p, (x, y), (x + w, y + h))
            if np.linalg.norm(p - q) < BODY_R:
                return True
        return False

    def move(self, vl, vr, dt):
        v, om = (vl + vr) / 2, (vr - vl) / TRACK
        self.th += om * dt
        step = v * dt * np.array([math.cos(self.th), math.sin(self.th)])
        if self.collides(self.p + step):
            self.collisions += not self._hit
            self._hit = True
            return                                     # body stops (wheels keep turning: odometry slips)
        self._hit = False
        self.p = self.p + step
        self.path += abs(v * dt)
        if np.linalg.norm(self.p - self.trail[-1]) > 0.05:
            self.trail.append(self.p.copy())

    def echo_cm(self, mount):
        mx, my, ma = mount
        c, s = math.cos(self.th), math.sin(self.th)
        o = self.p + (mx * c - my * s, mx * s + my * c)
        best = None
        for off in np.radians(np.linspace(-8, 8, 7)):
            a = self.th + math.radians(ma) + off
            d = np.array([math.cos(a), math.sin(a)])
            e, w = self.seg_d, self.seg_a - o
            den = d[0] * e[:, 1] - d[1] * e[:, 0]
            ok = np.abs(den) > 1e-9
            t = np.where(ok, (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / np.where(ok, den, 1), -1)
            u = np.where(ok, (w[:, 0] * d[1] - w[:, 1] * d[0]) / np.where(ok, den, 1), -1)
            hit = (t > 0) & (u >= 0) & (u <= 1)
            if not hit.any():
                continue
            i = np.where(hit)[0][np.argmin(t[hit])]
            normal = np.array([-e[i, 1], e[i, 0]]) / np.linalg.norm(e[i])
            if abs(normal @ d) < math.cos(math.radians(35)):
                continue                               # glancing: the echo bounces away
            best = t[i] if best is None else min(best, t[i])
        if best is None or best > 4.0:
            return -1.0
        return float(best * 100 + self.rng.normal(0, 0.5))

    def audio(self, snr_db):
        sim.MIC_POSITIONS_M = MIC_POSITIONS_M          # the REAL board geometry
        heading = 90 - math.degrees(self.th + math.radians(self.mount_yaw))
        ch = sim.record(self.p.copy(), heading, self.src, self.rng, snr_db=snr_db)
        return {c: np.clip(np.round(v * 3000), -32768, 32767) for c, v in ch.items()}


# ------------------------------------------------------------------ the loop that ties it together
class FakeUDP:
    def __init__(self, pico, down):
        self.pico, self.down = pico, down

    def sendto(self, data, addr):
        if not self.down():
            self.pico.handle_command(data.decode(), "udp", None)


class FakeTCP:
    def __init__(self, deliver, down):
        self.deliver, self.buf, self.down = deliver, b"", down

    def send(self, data):
        if self.down():
            raise OSError(11, "link down")             # what a full socket looks like to the Pico
        self.buf += data
        *lines, self.buf = self.buf.split(b"\n")
        for line in lines:
            self.deliver(line.decode())
        return len(data)


class SIL:
    def __init__(self, src, seed, snr_db=30.0, verbose=False, mount_yaw=0.0, limit_s=900,
                 area=(-0.5, 5.5, -0.5, 5.5), outage=None):
        self.outage = outage                            # (every_s, length_s): Wi-Fi link to the Pico dies
        self.verbose, self.snr, self.limit_s = verbose, snr_db, limit_s
        Clock.us = 0
        I2C.angles = {0: 0.0, 1: 0.0}
        self.world = World(src, seed, mount_yaw)
        with self.quiet():
            self.pico = p = load_pico()
            self.lap = L = load_laptop()
        self._imu()
        for i, s in enumerate(p.us_sensors):
            self._ultrasonic(s, i)
        for _ in range(5):
            p.sensors_task()
            Clock.sleep_us(20000)
        p.fusion.reset(p.yaw)
        p.tcp_client = FakeTCP(L.process_line, self.link_down)
        L.udp_sock = FakeUDP(p, self.link_down)
        L.time = types.SimpleNamespace(time=lambda: 1000.0 + Clock.us / 1e6, sleep=self.advance,
                                       strftime=sys.modules["time"].strftime)
        L.log_enabled = False
        L.MIC_SAVE_DIR = None
        L.save_measurements = lambda: None
        L.ESP32_HOST = "sil"
        L.SEEK_AREA = area
        L.MIC_MOUNT_YAW_DEG = L.DOA_OFFSET_DEG = mount_yaw
        L.mic_link = types.SimpleNamespace(record=self._record)
        self.next_cmd = 0
        self.advance(1.0)

    @contextlib.contextmanager
    def quiet(self):
        if self.verbose:
            yield
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                yield

    def _imu(self):
        world, P = self.world, self.pico
        drift = self.world.rng.normal(0, 0.02)           # deg/s

        class IMU:
            i2c_errors = 0
            _readings, _counts, _stamp = {}, {P.BNO_REPORT_GAME_ROTATION_VECTOR: 0}, {}
            last = -1e9
            prev = 0.0

            def poll(self):
                if Clock.us - self.last < 10000:
                    return
                yaw = math.degrees(world.th) + drift * Clock.us / 1e6
                rate = math.radians((yaw - self.prev) / max((Clock.us - self.last) / 1e6, 0.01)) if self.last > 0 else 0
                self.last, self.prev = Clock.us, yaw
                self._readings = {P.BNO_REPORT_GAME_ROTATION_VECTOR: (P.wrap_deg(yaw),),
                                  P.BNO_REPORT_GYROSCOPE: (0.0, 0.0, rate),
                                  P.BNO_REPORT_ACCELEROMETER: (0.0, 0.0, 9.81)}
                self._counts[P.BNO_REPORT_GAME_ROTATION_VECTOR] += 1
                self._stamp[P.BNO_REPORT_GAME_ROTATION_VECTOR] = Clock.us

            def _quaternion_to_euler(self, q):
                return 0.0, 0.0, q[0]

        P.bno = IMU()

    def _ultrasonic(self, s, i):
        world, P = self.world, self.pico

        def start():
            s.t_trig = Clock.us
            s.d = world.echo_cm(P.OBST_MOUNTS[i])
            s.state = 2

        s.start, s.stop, s.result_cm = start, lambda: None, lambda: s.d

    def link_down(self):
        if not self.outage:
            return False
        every, length = self.outage
        t = Clock.us / 1e6
        return t > 3.0 and t % every > every - length

    def _record(self, host, rate, seconds, **kw):
        assert rate == sim.FS
        self.advance(seconds + 1.0)                      # capture + transfer
        return self.world.audio(self.snr), rate

    def advance(self, seconds):
        P = self.pico
        end = Clock.us + int(seconds * 1e6)
        while Clock.us < end:
            if Clock.us / 1e6 > self.limit_s:
                self.lap.seek_stop.set()
            if Clock.us >= self.next_cmd:
                self.next_cmd = Clock.us + 50000
                self.lap.command_tick()
            dt = 0.01
            Clock.sleep_us(dt * 1e6)
            wheel = {"L": [], "R": []}
            for _n, m, side, d in P.motors:
                u = m.pwm.d / 65535 * (1 if m.in1.v else -1 if m.in2.v else 0)
                wheel[side].append(u * d)
            vl, vr = (VMAX * float(np.mean(wheel[k])) for k in ("L", "R"))
            self.world.move(vl, vr, dt)
            tick = 4096 / (2 * math.pi * WHEEL_R)
            I2C.angles[0] += vl * dt * tick              # bus 0 = physical LEFT (ENC_SIDES_SWAPPED)
            I2C.angles[1] += vr * dt * tick
            P.clock_us()
            P.sensors_task()
            P.ultrasonic_task()
            P.auto_drive_task()
            P.command_watchdog()
            P.motor_task()
            P.telemetry_task()

    def run(self):
        L = self.lap
        result = {}
        real_run = L.seek.Seeker.run

        def capture(seeker):
            result.update(real_run(seeker))
            return dict(result)

        L.seek.Seeker.run = capture
        messages = []
        real_notify = L.notify
        L.notify = lambda t: (messages.append(t), real_notify(t))
        try:
            with self.quiet():
                L.seek_task()
        finally:
            L.seek.Seeker.run = real_run
        w = self.world
        est = None if "est" not in result else np.array(result["est"]) + START_WORLD
        return dict(ok=bool(result.get("ok")), reads=result.get("reads", 0),
                    err=float("nan") if est is None else float(np.linalg.norm(est - w.src)),
                    stop=float(np.linalg.norm(w.p - w.src)), collisions=int(w.collisions),
                    seconds=Clock.us / 1e6, path=w.path, end=messages[-1] if messages else "",
                    est=est, trail=np.array(w.trail), src=w.src)


def plot(r, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(6, 6), dpi=110)
    ax.add_patch(Rectangle((0, 0), sim.ROOM, sim.ROOM, fill=False))
    for x, y, w, h in sim.OBSTACLES:
        ax.add_patch(Rectangle((x, y), w, h, fc="0.7"))
    ax.plot(*r["trail"].T, label="robot path (real Pico + laptop code)")
    ax.plot(*START_WORLD, "^", ms=10, label="start")
    ax.plot(*r["src"], "X", ms=12, label="true source")
    if r["est"] is not None:
        ax.plot(*r["est"], "+", ms=14, mew=3, label="estimate")
    ax.set(aspect="equal", xlim=(-0.1, 6.1), ylim=(-0.1, 6.1),
           title=f"{'arrived' if r['ok'] else 'gave up'}: {r['reads']} readings, error {100 * r['err']:.0f} cm")
    ax.legend(fontsize=8)
    fig.savefig(out)


def one(args):
    seed, kw = args
    try:
        return seed, SIL(sim.pick_source(seed), seed, **kw).run()
    except Exception as e:
        return seed, repr(e)


def summary(results, n):
    ok = [r for _, r in results if isinstance(r, dict)]
    good = [r for r in ok if r["ok"]]
    e = np.array([r["err"] for r in good]) if good else np.array([np.nan])
    print(f"ran {len(ok)}/{n} | arrived {len(good)} | est error median {100 * np.median(e):.0f} cm, "
          f"90% {100 * np.percentile(e, 90):.0f} cm, over 50 cm: {(e > 0.5).sum()} | readings median "
          f"{np.median([r['reads'] for r in ok]):.0f} | mission median {np.median([r['seconds'] for r in ok]):.0f} s"
          f" | runs with a collision: {sum(r['collisions'] > 0 for r in ok)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--snr", type=float, default=30.0)
    ap.add_argument("--outage", type=float, nargs=2, metavar=("EVERY_S", "LENGTH_S"), help="drop the Pico link periodically")
    ap.add_argument("--wide", action="store_true", help="use the default +-6 m search area instead of the room")
    a = ap.parse_args()
    kw = dict(snr_db=a.snr)
    if a.outage:
        kw["outage"] = tuple(a.outage)
    if a.wide:
        kw["area"] = (-6.0, 6.0, -6.0, 6.0)
    if a.n:
        results = []
        with Pool(os.cpu_count()) as pool:
            for s, r in pool.imap(one, [(s, kw) for s in range(a.n)]):
                results.append((s, r))
                print(f"seed {s:2d} " + (r if isinstance(r, str) else
                      f"ok={r['ok']!s:5s} err={100 * r['err']:4.0f} cm stop={100 * r['stop']:4.0f} cm reads={r['reads']:2d}"
                      f" t={r['seconds']:4.0f}s hits={r['collisions']}"), flush=True)
        summary(results, a.n)
    else:
        r = SIL(sim.pick_source(a.seed), a.seed, verbose=True, **kw).run()
        print({k: v for k, v in r.items() if k not in ("trail", "est", "src")})
        plot(r, "sil_mission.png")
        print("saved sil_mission.png")
