"""obstacle_map.py - occupancy grid from the three HC-SR04 sensors (front, +45 deg left, -45 deg right).

Frame: the Pico odometry frame (metres, origin where the robot booted / was last RESET_ODO'd, x forward, y left).
Each reading arrives together with the fused robot pose AT THE MOMENT OF THE READING, so a moving robot does not
smear the map with stale poses.

Sensor model (log-odds), per reading with range r along the sensor axis:
    cells inside the beam cone and closer than r - tol   -> evidence of FREE space
    cells inside the cone at r +- tol                    -> evidence of an OBSTACLE
    everything else                                      -> untouched (unknown)
A reading with no echo is IGNORED, not treated as free: a 45-degree-tilted HC-SR04 often hears nothing from a
perfectly solid wall because the sound bounces away from it (specular reflection).
Readings below 2 cm or above 4 m (HC-SR04 limits) are rejected.

Ghost / one-off echo rejection (HC-SR04s produce lots of these: multipath, specular bounces, noise):
  1. Temporal consistency gate: a reading is only used if at least `confirm_k - 1` of the previous
     `confirm_window` readings OF THE SAME SENSOR put their echo point within `confirm_tol_m` of this one
     (compared in WORLD coordinates, so a moving robot still confirms a static wall). An unconfirmed reading
     changes nothing: neither occupied nor free (a multipath ghost is usually too LONG, and letting it carve free
     space would erase a real wall).
  2. Weak per-hit evidence: one confirmed hit alone stays below the display threshold; a cell is shown only after
     several hits, ideally from different poses (the cone arcs then intersect at the real surface, so boundaries
     also get sharper instead of being drawn as wide 20-degree arcs).
  3. Strong, asymmetric clearing: free evidence is about as strong as hit evidence, and the negative clip is small,
     so a beam that passes through a ghost erases it quickly and a newly appearing obstacle shows up quickly.
  4. Forgetting: all log-odds decay toward "unknown" with time constant `decay_tau_s`. Surfaces that are seen
     again and again stay saturated; things seen once fade away. (Also limits how long odometry drift can smear.)
  5. Hits beyond `max_occ_m` only clear space: far echoes have a wide cone and are mostly multipath.
  6. Speckle filter on output: an occupied cell with fewer than `min_neighbors` occupied 8-neighbours is not
     reported.

The map is only as good as the odometry that places it: any pose drift smears walls. With three narrow sensors there
is no scan-matching to correct that, so treat it as a local, short-term obstacle picture.
"""
import math
import threading
import time
from collections import deque

import numpy as np

DEFAULT_MOUNTS = [   # (x forward, y left, axis angle deg CCW) in the robot frame, order = Pico sensor index 0,1,2
    (0.08, 0.05, 45.0),
    (0.10, 0.00, 0.0),
    (0.08, -0.05, -45.0),
]


class OccupancyGrid:
    def __init__(self, half_size_m=6.0, res_m=0.05, mounts=None, beam_half_deg=10.0,
                 min_cm=2.0, max_cm=400.0, tol_m=0.05,
                 l_occ=0.55, l_free=-0.45, l_max=3.0, l_min=-2.0, p_show=0.75,
                 confirm_k=2, confirm_window=3, confirm_tol_m=0.12, confirm_max_age_s=1.5,
                 decay_tau_s=150.0, max_occ_m=2.5, min_neighbors=1, clock=time.monotonic):
        self.res = res_m
        self.half = half_size_m
        self.n = int(round(2 * half_size_m / res_m))
        self.mounts = mounts or DEFAULT_MOUNTS
        self.beam = math.radians(beam_half_deg)
        self.min_m = min_cm / 100.0
        self.max_m = max_cm / 100.0
        self.tol = tol_m
        self.l_occ, self.l_free = l_occ, l_free
        self.l_max, self.l_min = l_max, l_min
        self.p_show = p_show
        self.confirm_k = max(1, int(confirm_k))
        self.confirm_tol = confirm_tol_m
        self.confirm_max_age = confirm_max_age_s
        self.decay_tau = decay_tau_s
        self.max_occ_m = max_occ_m
        self.min_neighbors = min_neighbors
        self._clock = clock
        self.lo = np.zeros((self.n, self.n))               # log-odds, index [iy, ix]
        centers = -half_size_m + (np.arange(self.n) + 0.5) * res_m
        self._cx = centers
        self._cy = centers
        self._lock = threading.Lock()
        # per sensor: recent echo points (t, wx, wy) for the consistency gate
        self._hist = [deque(maxlen=max(1, int(confirm_window))) for _ in self.mounts]
        self._last_decay = self._clock()
        self.accepted = 0
        self.rejected = 0          # out of range / no echo
        self.unconfirmed = 0       # in range but failed the consistency gate (likely ghosts)

    def clear(self):
        with self._lock:
            self.lo[:] = 0.0
            for h in self._hist:
                h.clear()
            self._last_decay = self._clock()
            self.accepted = 0
            self.rejected = 0
            self.unconfirmed = 0

    def sensor_pose(self, idx, x, y, heading_deg):
        """World position and axis angle (rad) of sensor idx for a robot pose."""
        mx, my, ma = self.mounts[idx]
        th = math.radians(heading_deg)
        c, s = math.cos(th), math.sin(th)
        return x + mx * c - my * s, y + mx * s + my * c, th + math.radians(ma)

    # ------------------------------------------------------------------ internals (call with the lock held)
    def _decay(self, now):
        if not self.decay_tau:
            return
        dt = now - self._last_decay
        if dt >= 0.5:                                      # whole-grid multiply, at most twice a second
            self.lo *= math.exp(-dt / self.decay_tau)
            self._last_decay = now

    def _confirmed(self, idx, now, wx, wy):
        """Push this echo point into the sensor history; True if enough recent echoes agree with it."""
        h = self._hist[idx]
        agree = 1
        for t, hx, hy in h:
            if now - t <= self.confirm_max_age and math.hypot(wx - hx, wy - hy) <= self.confirm_tol:
                agree += 1
        h.append((now, wx, wy))
        return agree >= self.confirm_k

    # ------------------------------------------------------------------ public API
    def add_reading(self, idx, dist_cm, x, y, heading_deg):
        """Returns True if the reading was used."""
        if idx < 0 or idx >= len(self.mounts) or not (dist_cm == dist_cm):
            return False
        r = dist_cm / 100.0
        if dist_cm <= 0 or r < self.min_m or r > self.max_m:
            with self._lock:
                self.rejected += 1
            return False
        sx, sy, axis = self.sensor_pose(idx, x, y, heading_deg)
        now = self._clock()
        wx, wy = sx + r * math.cos(axis), sy + r * math.sin(axis)
        with self._lock:
            self._decay(now)
            if not self._confirmed(idx, now, wx, wy):
                self.unconfirmed += 1
                return False
        mark_occ = r <= self.max_occ_m
        r_free = min(r, self.max_occ_m + self.tol) if not mark_occ else r
        reach = r_free + self.tol + self.res
        ix0 = max(int((sx - reach + self.half) / self.res), 0)
        ix1 = min(int((sx + reach + self.half) / self.res) + 1, self.n)
        iy0 = max(int((sy - reach + self.half) / self.res), 0)
        iy1 = min(int((sy + reach + self.half) / self.res) + 1, self.n)
        if ix0 >= ix1 or iy0 >= iy1:
            return False                                   # sensor outside the mapped area
        dx = self._cx[ix0:ix1][None, :] - sx
        dy = self._cy[iy0:iy1][:, None] - sy
        rho = np.hypot(dx, dy)
        dang = np.arctan2(dy, dx) - axis
        dang = (dang + math.pi) % (2 * math.pi) - math.pi
        in_cone = (np.abs(dang) <= self.beam) & (rho > 0.0)
        free = in_cone & (rho < r_free - self.tol)
        occ = in_cone & (np.abs(rho - r) <= self.tol) if mark_occ else None
        with self._lock:
            sub = self.lo[iy0:iy1, ix0:ix1]
            sub[free] += self.l_free
            if occ is not None:
                sub[occ] += self.l_occ
            np.clip(sub, self.l_min, self.l_max, out=sub)
            self.accepted += 1
        return True

    def probability(self):
        """Occupancy probability per cell, shape (n, n) indexed [iy, ix]; 0.5 = unknown."""
        with self._lock:
            self._decay(self._clock())
            lo = self.lo.copy()
        return 1.0 - 1.0 / (1.0 + np.exp(lo))

    def extent(self):
        return (-self.half, self.half, -self.half, self.half)

    def occupied_mask(self, p_thr=None):
        """Boolean (n, n) mask of cells believed occupied, after the speckle filter."""
        p = self.probability()
        occ = p > (self.p_show if p_thr is None else p_thr)
        if self.min_neighbors > 0 and occ.any():
            o = np.pad(occ, 1).astype(np.int8)
            nb = sum(o[1 + dy:o.shape[0] - 1 + dy, 1 + dx:o.shape[1] - 1 + dx]
                     for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
            occ &= nb >= self.min_neighbors
        return occ

    def occupied_points(self, p_thr=None):
        iy, ix = np.nonzero(self.occupied_mask(p_thr))
        return np.stack([self._cx[ix], self._cy[iy]], axis=1) if len(ix) else np.zeros((0, 2))
