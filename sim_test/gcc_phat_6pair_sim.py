"""6-pair GCC-PHAT DOA on SIMULATED 4-mic audio, plus a source-seeking robot.

Same array and solver as gcc_phat_6pair.py:
  4 cm x 4 cm square (+x right, +y front), {0: FL, 1: FR, 3: RL, 2: RR}, 6 pairs,
  16x IFFT upsampling, positive peak, max_tau = 1.5 d/c, lstsq, 0 = front, 90 = right.
New: 44.1 kHz audio with room echoes (image sources), mic noise, obstacle blocking and
diffraction. No gain/phase mismatch or mic misplacement. Power vector not used.

Usage:
    python gcc_phat_6pair_sim.py errors                 # DOA error tables
    python gcc_phat_6pair_sim.py mission [--seed N]     # robot run -> mission.gif
    python gcc_phat_6pair_sim.py trials  [--n 40]       # many missions, statistics
    python gcc_phat_6pair_sim.py recordings DIR [DIR..] # old vs band-masked PHAT on real data
Needs numpy, scipy, matplotlib, pillow.
"""
from __future__ import annotations

import argparse
import heapq
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfiltfilt

# ============================ ARRAY (same as your file) ============================
FS = 44100
C = 343.0
INTERP_FACTOR = 16
H = 0.02
MIC_POSITIONS_M = {0: (-H, H), 1: (H, H), 2: (H, -H), 3: (-H, -H)}   # (right, front)
ALL_6_PAIRS = ((1, 0), (2, 0), (3, 0), (2, 1), (3, 1), (3, 2))

# ============================ ENVIRONMENT (tune these) =============================
ROOM = 6.0                  # m, square floor
CEIL = 3.0                  # m
RT60 = 0.5                  # s, ordinary furnished room
SNR_1M_DB = 30.0            # speaker level above mic noise, measured 1 m away
MIC_Z, SRC_Z = 0.10, 0.30   # m
CAPTURE_S = 0.5             # s of audio per reading (robot stationary)
RIR_S = 0.25                # s of echoes simulated
OBSTACLES = [(1.5, 1.0, 1.0, 1.0), (3.5, 2.5, 1.0, 1.5)]   # x, y, w, h; taller than mics
BOT = 0.04
START = np.array([0.5, 0.5])

# Estimator used by the robot
BAND = None                 # no filter (best in simulation); or e.g. (500.0, 8000.0)
MODE = "mask"               # "mask" = band-limit INSIDE PHAT; "filter" = your current way


# ============================ ESTIMATOR ============================
def gcc_phat(sig, ref, fs, max_tau, interp=INTERP_FACTOR, band=None):
    """Delay of `sig` relative to `ref` (positive = sig arrives later)."""
    n = len(sig) + len(ref)
    R = np.fft.rfft(sig, n) * np.conj(np.fft.rfft(ref, n))
    R /= np.abs(R) + 1e-15
    if band is not None:                       # throw away out-of-band bins AFTER whitening
        f = np.fft.rfftfreq(n, 1 / fs)
        R[(f < band[0]) | (f > band[1])] = 0
    cc = np.fft.irfft(R, n * interp)
    m = int(max_tau * fs * interp)
    cc = np.concatenate((cc[-m:], cc[:m + 1]))
    return (int(np.argmax(cc)) - m) / (fs * interp)


def estimate_6pair_deg(channels, sample_rate, bandpass_hz=BAND, mode=MODE):
    band = None
    if bandpass_hz is not None and mode == "filter":
        sos = butter(4, bandpass_hz, btype="bandpass", fs=sample_rate, output="sos")
        channels = {k: sosfiltfilt(sos, v) for k, v in channels.items()}
    elif bandpass_hz is not None:
        band = bandpass_hz
    A, b = [], []
    for i, j in ALL_6_PAIRS:
        delta = np.array(MIC_POSITIONS_M[i]) - np.array(MIC_POSITIONS_M[j])
        tau = gcc_phat(channels[i], channels[j], sample_rate,
                       max_tau=1.5 * np.linalg.norm(delta) / C, band=band)
        A.append(delta)
        b.append(-tau * C)
    u = np.linalg.lstsq(np.array(A), np.array(b), rcond=None)[0]
    return float(np.degrees(np.arctan2(u[0], u[1])) % 360.0)


# ============================ ACOUSTIC SIMULATOR ============================
def segment_hits_box(a, b, box, shrink=1e-6):
    x, y, w, h = box
    d, t0, t1 = b - a, 0.0, 1.0
    for k, (lo, hi) in enumerate(((x + shrink, x + w - shrink), (y + shrink, y + h - shrink))):
        if abs(d[k]) < 1e-12:
            if not lo < a[k] < hi:
                return False
        else:
            u, v = sorted(((lo - a[k]) / d[k], (hi - a[k]) / d[k]))
            t0, t1 = max(t0, u), min(t1, v)
    return t0 < t1


def line_of_sight(a, b):
    return not any(segment_hits_box(a, b, o) for o in OBSTACLES)


def echo_sources(src, rt60):
    """Image-source method for a shoebox room: positions and gains (direct path first)."""
    if rt60 <= 0:
        return np.array([[src[0], src[1], SRC_Z]]), np.array([1.0])
    L = np.array([ROOM, ROOM, CEIL])
    V, S = L.prod(), 2 * (L[0]*L[1] + L[0]*L[2] + L[1]*L[2])
    alpha = 1 - np.exp(-0.161 * V / (S * rt60))               # Eyring
    refl = np.sqrt(1 - alpha)
    s, reach = np.array([src[0], src[1], SRC_Z]), C * RIR_S
    axes = []
    for k in range(3):
        n = np.arange(-int(reach / (2 * L[k])) - 1, int(reach / (2 * L[k])) + 2)
        pos = np.concatenate((2 * n * L[k] + s[k], 2 * n * L[k] - s[k]))
        order = np.concatenate((np.abs(2 * n), np.abs(2 * n - 1)))
        axes.append((pos, order))
    X, Y, Z = np.meshgrid(*[a[0] for a in axes], indexing="ij")
    Ox, Oy, Oz = np.meshgrid(*[a[1] for a in axes], indexing="ij")
    pts = np.stack((X.ravel(), Y.ravel(), Z.ravel()), 1)
    order = (Ox + Oy + Oz).ravel()
    keep = np.linalg.norm(pts - s, axis=1) < reach
    pts, order = pts[keep], order[keep]
    first = np.argsort(order, kind="stable")
    return pts[first], refl ** order[first]


TAPS = 32
def build_rir(mic, pts, gains):
    """Impulse response with windowed-sinc fractional delays."""
    length = int(RIR_S * FS)                      # MUST be identical for every mic
    dist = np.linalg.norm(pts - mic, axis=1)
    near = dist / C * FS < length - TAPS
    dist, gains = dist[near], gains[near]
    t = dist / C * FS
    base = np.floor(t).astype(int)
    k = np.arange(-TAPS // 2 + 1, TAPS // 2 + 1)
    x = k[None, :] - (t - base)[:, None]
    taps = np.sinc(x) * (0.5 + 0.5 * np.cos(2 * np.pi * x / TAPS))
    idx = (base[:, None] + k[None, :]).ravel() + TAPS
    val = (taps * (gains / np.maximum(dist, 0.1))[:, None]).ravel()
    return np.bincount(idx, val, minlength=length + 2 * TAPS)


def record(pos, heading_deg, src, rng, rt60=RT60, snr_db=SNR_1M_DB, obstacles=True):
    """4-channel capture. heading_deg is compass style (0 = +y, 90 = +x)."""
    pts, gains = echo_sources(src, rt60)
    gains = gains.copy()
    if obstacles and not line_of_sight(pos, src):
        gains[0] *= 0.1                                        # -20 dB leaks through
        extra_p, extra_g = [], []
        for x, y, w, h in OBSTACLES:                           # bend around visible corners
            for c in np.array([(x, y), (x+w, y), (x, y+h), (x+w, y+h)]):
                if line_of_sight(pos, c) and line_of_sight(c, src):
                    d1, d2 = np.linalg.norm(c - pos), np.linalg.norm(src - c)
                    v = pos + (c - pos) / d1 * (d1 + d2)       # appears to come from corner
                    extra_p.append((v[0], v[1], SRC_Z))
                    extra_g.append(0.3)
        if extra_p:
            pts = np.vstack((pts, extra_p))
            gains = np.concatenate((gains, extra_g))
    h = np.radians(heading_deg)
    front, right = np.array([np.sin(h), np.cos(h)]), np.array([np.cos(h), -np.sin(h)])
    n = int(CAPTURE_S * FS)
    dry = rng.standard_normal(n + int(RIR_S * FS) + 4 * TAPS)  # white-noise speaker
    out = {}
    for ch, (mx, my) in MIC_POSITIONS_M.items():
        p = pos + mx * right + my * front
        rir = build_rir(np.array([p[0], p[1], MIC_Z]), pts, gains)
        wet = fftconvolve(dry, rir)[len(rir):len(rir) + n]     # steady-state part
        out[ch] = wet + rng.standard_normal(n) * 10 ** (-snr_db / 20)
    return out


def compass(v):
    return np.degrees(np.arctan2(v[0], v[1])) % 360.0

def ang_err(a, b):
    return (a - b + 180) % 360 - 180

def inside_obstacle(p, pad=0.0):
    return any(x - pad <= p[0] <= x+w+pad and y - pad <= p[1] <= y+h+pad
               for x, y, w, h in OBSTACLES)

def random_free_point(rng, margin=0.3):
    while True:
        p = rng.uniform(margin, ROOM - margin, 2)
        if not inside_obstacle(p, 0.2):
            return p


# ============================ 1. ERROR TABLES ============================
CFG = [("filter 80-1000 (yours)", (80, 1000), "filter"),
       ("filter 300-3400 (yours)", (300, 3400), "filter"),
       ("mask 300-3400", (300, 3400), "mask"),
       ("mask 500-8000", (500, 8000), "mask"),
       ("no filter (robot uses)", None, "mask")]


def condition(job, n=150):
    label, configs, want_los, kw = job
    rng = np.random.default_rng(1)
    errs = {name: [] for name, *_ in configs}
    count = 0
    while count < n:
        pos, src, head = random_free_point(rng), random_free_point(rng), rng.uniform(0, 360)
        if np.linalg.norm(src - pos) < 0.5 or line_of_sight(pos, src) != want_los:
            continue
        count += 1
        ch = record(pos, head, src, rng, **kw)
        for name, band, mode in configs:
            est = estimate_6pair_deg(ch, FS, band, mode) + head
            errs[name].append(abs(ang_err(est, compass(src - pos))))
    lines = []
    for name, e in errs.items():
        e = np.array(e)
        lines.append(f"  {label:22s} {name:24s} median {np.median(e):5.1f}  90% {np.percentile(e, 90):6.1f}"
                     f"  >20deg {100*np.mean(e > 20):4.0f}%")
    return "\n".join(lines)


def error_tables():
    best = [CFG[4]]
    jobs = [("no echo, 30 dB", CFG, True, dict(rt60=0)),
            ("no echo, 10 dB", CFG, True, dict(rt60=0, snr_db=10)),
            ("echo 0.5 s, 30 dB", CFG, True, {}),
            ("echo 0.3 s, 30 dB", best, True, dict(rt60=0.3)),
            ("echo 0.7 s, 30 dB", best, True, dict(rt60=0.7)),
            ("echo 0.5 s, 20 dB", best, True, dict(snr_db=20)),
            ("echo 0.5 s, 10 dB", best, True, dict(snr_db=10)),
            ("BLOCKED, echo 0.5 s", [CFG[1], CFG[3], CFG[4]], False, {})]
    print("DOA error in degrees, 150 random positions per row\n")
    with Pool() as pool:
        for text in pool.imap(condition, jobs):
            print(text, flush=True)


# ============================ 2. LOCALISER (grid Bayes filter) ============================
class Localiser:
    """Probability of the source being in each 5 cm cell. Tolerates wild bearings."""
    SIGMA = 8.0      # deg, normal bearing error
    P_BAD = 0.15     # chance a reading is nonsense (echo / blocked)
    RADIUS = 0.4     # m
    MASS = 0.90      # probability that must lie within RADIUS to call it locked

    def __init__(self):
        g = np.arange(0.025, ROOM, 0.05)
        self.X, self.Y = np.meshgrid(g, g, indexing="ij")
        self.logp = np.zeros_like(self.X)
        self.history, self.n = [], 0

    def update(self, pos, bearing):
        dx, dy = self.X - pos[0], self.Y - pos[1]
        err = ang_err(np.degrees(np.arctan2(dx, dy)), bearing)
        good = np.exp(-0.5 * (err / self.SIGMA) ** 2) / (self.SIGMA * np.sqrt(2 * np.pi))
        self.logp += np.log((1 - self.P_BAD) * good + self.P_BAD / 360)
        self.logp -= self.logp.max()
        self.n += 1
        p = np.exp(self.logp)
        p /= p.sum()
        i = np.unravel_index(np.argmax(p), p.shape)
        near = np.hypot(self.X - self.X[i], self.Y - self.Y[i]) < self.RADIUS
        self.mass = float(p[near].sum())
        self.est = np.array([(p * self.X)[near].sum(), (p * self.Y)[near].sum()]) / self.mass
        self.history.append(self.est)
        self.prob = p

    @property
    def converged(self):
        h = self.history
        return (self.n >= 4 and self.mass >= self.MASS
                and max(np.linalg.norm(h[-1] - q) for q in h[-3:]) < 0.25)


# ============================ 3. ROBOT ============================
FOV, VIEW, THRESH, CLEAR = 45.0, 1.0, 0.35, 0.15
RES, STEP, READ_EVERY, ARRIVE, MAX_READS = 0.05, 0.05, 0.6, 0.15, 30
NC = int(round(ROOM / RES))
K = int(np.ceil((CLEAR + BOT / 2) / RES))
INFLATE = [(i, j) for i in range(-K, K+1) for j in range(-K, K+1)
           if np.hypot(i, j) * RES <= CLEAR + BOT / 2]
cell = lambda p: (int(np.clip(p[0]/RES, 0, NC-1)), int(np.clip(p[1]/RES, 0, NC-1)))


class Robot:
    def __init__(self, src, seed, keep_frames=False):
        self.src, self.rng = src, np.random.default_rng(seed)    # src: used ONLY by the simulator
        self.pos, self.head = START.copy(), 45.0
        self.seen = np.zeros((NC, NC), bool)
        self.blocked = np.zeros((NC, NC), bool)
        self.loc, self.trail, self.reads = Localiser(), [self.pos.copy()], []
        self.frames, self.keep, self.replans = [], keep_frames, 0

    def snap(self, status, hold=1):
        if not self.keep:
            return
        f = dict(pos=self.pos.copy(), head=self.head, trail=np.array(self.trail),
                 seen=np.argwhere(self.seen), reads=list(self.reads), status=status,
                 est=self.loc.est.copy() if self.loc.n >= 2 else None,
                 prob=self.loc.prob.astype(np.float32) if self.loc.n else None)
        self.frames += [f] * hold

    def sense(self):
        for a in np.radians(self.head + np.linspace(-FOV/2, FOV/2, 31)):
            d = np.array([np.sin(a), np.cos(a)])
            p = self.pos + np.arange(0.02, VIEW, 0.01)[:, None] * d
            p = p[np.all((p >= 0) & (p <= ROOM), axis=1)]
            hit = np.zeros(len(p), bool)
            for x, y, w, h in OBSTACLES:
                hit |= (p[:, 0] >= x) & (p[:, 0] <= x+w) & (p[:, 1] >= y) & (p[:, 1] <= y+h)
            if hit.any():
                i, j = cell(p[np.argmax(hit)])
                if not self.seen[i, j]:
                    self.seen[i, j] = True
                    for di, dj in INFLATE:
                        if 0 <= i+di < NC and 0 <= j+dj < NC:
                            self.blocked[i+di, j+dj] = True

    def listen(self):
        ch = record(self.pos, self.head, self.src, self.rng)
        bearing = (estimate_6pair_deg(ch, FS) + self.head) % 360
        self.reads.append((self.pos.copy(), bearing))
        self.loc.update(self.pos, bearing)
        lock = f"  |  confidence {100*self.loc.mass:.0f}%" if self.loc.n >= 2 else ""
        self.snap(f"Reading #{self.loc.n}: bearing {bearing:.0f}°{lock}", hold=6)
        return bearing

    def line_free(self, a, b):
        n = int(np.linalg.norm(b - a) / (RES/3)) + 2
        pts = a + (b - a) * np.linspace(0, 1, n)[:, None]
        i = np.clip((pts / RES).astype(int), 0, NC-1)
        return not self.blocked[i[:, 0], i[:, 1]].any()

    def plan(self, goal):
        """Straight line if clear, else A* (unseen = free) with corner shortcutting."""
        if self.blocked[cell(goal)]:                           # estimate sits on an obstacle
            free = (np.argwhere(~self.blocked) + 0.5) * RES
            goal = free[np.argmin(np.linalg.norm(free - goal, axis=1))]
        if self.line_free(self.pos, goal):
            return [goal]
        s, g = cell(self.pos), cell(goal)
        q, cost, par = [(0, s)], {s: 0}, {}
        while q:
            _, c = heapq.heappop(q)
            if c == g:
                break
            for di, dj in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                n = (c[0]+di, c[1]+dj)
                if not (0 <= n[0] < NC and 0 <= n[1] < NC) or (self.blocked[n] and not self.blocked[c]):
                    continue
                new = cost[c] + np.hypot(di, dj) * (20 if self.blocked[n] else 1)
                if new < cost.get(n, 1e18):
                    cost[n], par[n] = new, c
                    heapq.heappush(q, (new + np.hypot(n[0]-g[0], n[1]-g[1]), n))
        if g not in par:
            return None
        cells = [g]
        while cells[-1] != s:
            cells.append(par[cells[-1]])
        pts = [(np.array(c) + 0.5) * RES for c in cells[::-1]][1:-1] + [goal]
        path, here, i = [], self.pos, 0
        while i < len(pts):
            j = next((k for k in range(len(pts)-1, i, -1) if self.line_free(here, pts[k])), i)
            path.append(pts[j]); here = pts[j]; i = j + 1
        return path

    def drive(self, goal, distance, status):
        """Follow a (re)planned path to goal for up to `distance` metres."""
        path, done, replanned, ticks = self.plan(goal), 0.0, False, 0
        while path and done < distance and ticks < 200:
            ticks += 1
            d = path[0] - self.pos
            L = np.linalg.norm(d)
            if L < 1e-6:
                path.pop(0)
                continue
            self.head = compass(d)
            self.sense()
            ahead = self.pos + d / L * min(L, THRESH)
            if not replanned and not self.line_free(self.pos, ahead) and not self.blocked[cell(self.pos)]:
                path, replanned = self.plan(goal), True       # one replan per step, no loops
                self.replans += 1
                self.snap("Obstacle ahead: replanning", hold=3)
                continue
            step = min(STEP, L)
            nxt = self.pos + d / L * step
            if self.blocked[cell(nxt)] and not self.blocked[cell(self.pos)]:
                break                                           # never drive into a seen margin
            replanned = False
            if inside_obstacle(nxt, BOT/2):
                raise RuntimeError("collision")
            self.pos, done = nxt, done + step
            self.trail.append(nxt.copy())
            self.sense()
            self.snap(status)
        return done

    def run(self):
        side = 1
        # Phase A: widen the baseline until there is a rough fix
        bearing = self.listen()
        while not (self.loc.n >= 3 and self.loc.mass >= 0.5) and self.loc.n < MAX_READS:
            for off, dist in [(s*side*a, d) for a in (65, 40, 100) for d in (1.2, 0.8) for s in (1, -1)]:
                h = np.radians(bearing + off)
                goal = self.pos + dist * np.array([np.sin(h), np.cos(h)])
                if np.all((goal > 0.2) & (goal < ROOM-0.2)) and not self.blocked[cell(goal)]:
                    break
            side = -side
            self.drive(goal, 1.2, "Searching: moving to next listening point")
            bearing = self.listen()
        # Phase B: go to the estimate, listening on the way to tighten the lock
        while self.loc.n < MAX_READS:
            if np.linalg.norm(self.pos - self.loc.est) < ARRIVE and self.loc.converged:
                break
            moved = self.drive(self.loc.est, READ_EVERY, "Driving to estimate, still listening")
            if moved < 0.1:                                    # at the goal: sidestep and re-check
                a = np.radians(self.rng.uniform(0, 360))
                self.drive(np.clip(self.pos + 0.4*np.array([np.sin(a), np.cos(a)]), 0.2, ROOM-0.2),
                           0.4, "Checking from another side")
            self.listen()
        ok = self.loc.converged and np.linalg.norm(self.pos - self.loc.est) < ARRIVE + 0.1
        err = np.linalg.norm(self.loc.est - self.src)
        self.snap(f"{'Arrived' if ok else 'Gave up'}  |  {self.loc.n} readings  |  "
                  f"true error {100*err:.0f} cm", hold=30)
        return ok, err, np.linalg.norm(self.pos - self.src), self.loc.n


def pick_source(seed):
    rng = np.random.default_rng(1000 + seed)
    while True:
        p = random_free_point(rng)
        if np.linalg.norm(p - START) > 3.0:
            return p


def render(frames, src, out="mission.gif"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle, Wedge
    from PIL import Image

    BG, FG = "#1a1a2e", "#c8c8d8"
    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=100, facecolor=BG)
    fig.subplots_adjust(left=0.08, right=0.96, bottom=0.10, top=0.93)
    images, durations, last = [], [], None
    for f in frames:
        if f is last:
            durations[-1] += 80
            continue
        last = f
        ax.clear(); ax.set_facecolor(BG)
        ax.set(xlim=(-0.1, ROOM+0.1), ylim=(-0.1, ROOM+0.1), aspect="equal")
        ax.set_title("Robot Simulation – Trajectory", color=FG)
        ax.tick_params(colors=FG)
        for s in ax.spines.values():
            s.set_color("#555577")
        if f["prob"] is not None:                               # where the bot thinks the source is
            p = (f["prob"] / f["prob"].max()) ** 0.35
            rgba = np.zeros((NC, NC, 4))
            rgba[..., 0], rgba[..., 1], rgba[..., 3] = 1.0, 0.65, 0.55 * p.T
            ax.imshow(rgba, origin="lower", extent=(0, ROOM, 0, ROOM), zorder=1)
        ax.add_patch(Rectangle((0, 0), ROOM, ROOM, fill=False, ec="white", lw=2))
        for x, y, w, h in OBSTACLES:
            ax.add_patch(Rectangle((x, y), w, h, fc="#4a4a6a", ec="#8888bb", zorder=2))
        if len(f["seen"]):
            q = (f["seen"] + 0.5) * RES
            ax.plot(q[:, 0], q[:, 1], "s", ms=3, color="#ff6b9d", label="Seen obstacle")
        for k, (p0, b) in enumerate(f["reads"]):
            a = np.radians(b)
            e = p0 + 1.0 * np.array([np.sin(a), np.cos(a)])
            ax.plot([p0[0], e[0]], [p0[1], e[1]], color="#ffd166", lw=1.2,
                    alpha=0.8, label="Measured bearing" if k == 0 else None)
            ax.plot(*p0, "o", color="#ffd166", ms=4)
        mdeg = 90 - f["head"]
        ax.add_patch(Wedge(f["pos"], VIEW, mdeg-FOV/2, mdeg+FOV/2, color="#4cc9f0", alpha=0.2))
        ax.plot(f["trail"][:, 0], f["trail"][:, 1], color="#4cc9f0", lw=2, label="Trajectory")
        ax.plot(*START, "^", color="#b7ffb7", ms=10, ls="none", label="Start")
        ax.plot(*src, "X", color="#ff4d4d", ms=12, ls="none", label="True source (hidden from bot)")
        if f["est"] is not None:
            ax.plot(*f["est"], "X", color="#ffa500", ms=8, ls="none", label="Est. source")
        ax.add_patch(Rectangle(f["pos"] - BOT/2, BOT, BOT, fc="#2ee59d", zorder=6))
        ax.plot(*f["pos"], "o", ms=11, mfc="none", mec="#2ee59d", mew=1.5, zorder=6)
        ax.legend(loc="lower right", fontsize=7, facecolor="#2a2a45", labelcolor=FG)
        ax.text(0.5, -0.09, f["status"], transform=ax.transAxes, ha="center", color="white")
        fig.canvas.draw()
        img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        images.append(img.quantize(colors=128, dither=Image.Dither.NONE))
        durations.append(80)
    images[0].save(out, save_all=True, append_images=images[1:], duration=durations,
                   loop=0, optimize=True)


def one_trial(s):
    try:
        return s, Robot(pick_source(s), s).run()
    except RuntimeError as e:
        return s, str(e)


def trials(n):
    res = []
    with Pool() as pool:
        for s, r in pool.imap(one_trial, range(n)):
            if isinstance(r, str):
                print("seed", s, "failed:", r)
                continue
            res.append(r)
            ok, err, dist, reads = r
            print(f"seed {s:2d} ok={ok!s:5s} est_err={100*err:5.0f} cm  stop_dist={100*dist:5.0f} cm  reads={reads}",
                  flush=True)
    a = np.array(res, float)
    good = a[:, 0] == 1
    print(f"\n{len(a)}/{n} ran | reported arrival {good.sum()} | of those: error median "
          f"{100*np.median(a[good,1]):.0f} cm, 90% {100*np.percentile(a[good,1],90):.0f} cm, "
          f"over 50 cm: {(a[good,1] > 0.5).sum()} | readings median {np.median(a[:,3]):.0f}")


# ============================ 4. YOUR REAL RECORDINGS ============================
def recordings(folders):
    """Run from your repo (like the original script) so the `app` package imports."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.tdoa_session import load_capture
    from app.gcc_phat_6pair import parse_true_deg_360      # your original, same folder

    caps = []
    for folder in map(Path, folders):
        for d in sorted(folder.glob("sync_*")):
            if d.is_dir():
                arrs, sr, meta = load_capture(d)
                truth = parse_true_deg_360(d.name, meta)
                if truth is not None:
                    caps.append((arrs, sr, truth))
    if not caps:
        sys.exit("No captures with a known angle found.")
    for mode, band in [("mask", None)] + [(m, b) for m in ("filter", "mask")
                       for b in ((80, 1000), (300, 3400), (500, 8000), (1000, 10000))]:
        errs, signed = [], []
        for arrs, sr, truth in caps:
            n = min(map(len, arrs.values()))
            step = min(n, int(sr))                  # short clips: use all of it
            a = np.radians([estimate_6pair_deg(
                {c: np.asarray(v[i*step:(i+1)*step], float) for c, v in arrs.items()},
                sr, band, mode) for i in range(n // step)])
            est = np.degrees(np.angle(np.exp(1j * a).mean()))
            errs.append(abs(ang_err(est, truth)))
            signed.append(abs(ang_err(est, -truth)))
        name = "no filter" if band is None else f"{mode:6s} {band[0]:5d}-{band[1]:5d} Hz"
        print(f"{name:24s} median {np.median(errs):6.1f}  "
              f"mean {np.mean(errs):6.1f}   (if angle labels are counter-clockwise: "
              f"median {np.median(signed):6.1f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["errors", "mission", "trials", "recordings"])
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=40)
    args = ap.parse_args()
    if args.cmd == "errors":
        error_tables()
    elif args.cmd == "trials":
        trials(args.n)
    elif args.cmd == "recordings":
        recordings(args.folders)
    else:
        src = pick_source(args.seed)
        bot = Robot(src, args.seed, keep_frames=True)
        ok, err, dist, reads = bot.run()
        print(f"ok={ok} readings={reads} error={100*err:.0f} cm source={src.round(2)} replans={bot.replans}")
        render(bot.frames, src)
        print("saved mission.gif")
