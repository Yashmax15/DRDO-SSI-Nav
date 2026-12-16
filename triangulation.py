"""triangulation.py - locate a sound source from several direction-of-arrival (DOA) recordings.

Each recording gives: where the robot was (x, y, heading) and the DOA measured in the robot frame.
The world bearing of that recording is  bearing = DOA_SIGN * doa + DOA_OFFSET + heading  (all degrees, CCW from +x);
that conversion is done by the caller and passed in, this module only sees world bearings.

Method: every recording defines a ray  p_i + t * d_i  (t > 0).  The source estimate is the point that minimises the
weighted sum of squared PERPENDICULAR distances to all rays (closed-form 2x2 solve, 5 reweighting passes so that a
fixed angular error counts for more on long rays).  From the same weights we get a covariance, i.e. an honest
"how well is the source pinned down" number (sigma, metres).

Lazy start: nothing is estimated until `min_measurements` (3) recordings exist.

Convergence = all of
    * enough recordings                                   (n >= min_measurements)
    * geometry is not degenerate                          (rays are not (almost) parallel -> small sigma)
    * the rays agree with each other                      (rms perpendicular residual small)
    * most rays point TOWARDS the estimate                (otherwise the DOA sign/offset convention is wrong)
    * the estimate did not jump when the newest recording was added   (shift vs. the estimate without it)
"""
import math
import threading
import numpy as np


class Estimate:
    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.n = 0
        self.sigma_m = float("inf")        # 1-sigma uncertainty, major axis of the error ellipse
        self.sigma_minor_m = float("inf")
        self.cov = None
        self.rms_resid_m = float("inf")    # rms perpendicular distance of the rays to the estimate
        self.resid_m = []                  # signed perpendicular distance per ray
        self.t_along_m = []                # distance from each robot position to the estimate along its ray (<0 = behind)
        self.n_behind = 0
        self.shift_m = None                # distance to the estimate computed WITHOUT the newest recording (None if n/a)
        self.converged = False
        self.reasons = []                  # why it is not converged (empty if converged)

    def summary(self):
        s = f"X={self.x:.2f} m  Y={self.y:.2f} m  (+-{self.sigma_m:.2f} m, n={self.n}, rms residual {self.rms_resid_m:.2f} m"
        s += f", shift {self.shift_m:.2f} m)" if self.shift_m is not None else ")"
        return s


def solve(points, bearings_deg, sigma_deg=10.0, r_min=0.3, iters=5):
    """Weighted least-squares ray intersection. points: (n,2); bearings: (n,) world degrees CCW from +x.
    Returns dict(x, y, cov, resid, t_along) or None when the rays are (nearly) parallel / n < 2."""
    P = np.asarray(points, dtype=float).reshape(-1, 2)
    phi = np.radians(np.asarray(bearings_deg, dtype=float).reshape(-1))
    n = len(phi)
    if n < 2:
        return None
    d = np.stack([np.cos(phi), np.sin(phi)], axis=1)          # ray directions
    nv = np.stack([-np.sin(phi), np.cos(phi)], axis=1)        # ray normals
    sig = math.radians(sigma_deg)
    r = np.ones(n)
    s = None
    A = None
    for _ in range(iters):
        w = 1.0 / (np.maximum(r, r_min) * sig) ** 2           # perpendicular std at range r is r * sigma
        A = np.zeros((2, 2))
        b = np.zeros(2)
        for i in range(n):
            nn = np.outer(nv[i], nv[i])
            A += w[i] * nn
            b += w[i] * nn @ P[i]
        if abs(np.linalg.det(A)) < 1e-12 * max(1.0, np.trace(A) ** 2) or np.linalg.cond(A) > 1e9:
            return None
        s = np.linalg.solve(A, b)
        r = np.linalg.norm(s - P, axis=1)
    diff = s - P
    return {
        "x": float(s[0]), "y": float(s[1]),
        "cov": np.linalg.inv(A),
        "resid": (nv * diff).sum(axis=1),
        "t_along": (d * diff).sum(axis=1),
    }


class Triangulator:
    def __init__(self, sigma_deg=10.0, min_measurements=3, converge_shift_m=0.25,
                 converge_sigma_m=0.5, converge_resid_m=0.2, behind_tol_m=0.3):
        self.sigma_deg = sigma_deg
        self.min_n = min_measurements
        self.shift_thr = converge_shift_m
        self.sigma_thr = converge_sigma_m
        self.resid_thr = converge_resid_m
        self.behind_tol = behind_tol_m
        self._m = []
        self._lock = threading.Lock()
        self._next_id = 1

    # ---------------- measurements ----------------
    def add(self, x, y, heading_deg, doa_deg, bearing_deg, frame=None, extra=None):
        with self._lock:
            m = {"id": self._next_id, "x": float(x), "y": float(y), "heading": float(heading_deg),
                 "doa": float(doa_deg), "bearing": float(bearing_deg) % 360.0, "frame": frame}
            if extra:
                m.update(extra)
            self._next_id += 1
            self._m.append(m)
            return dict(m)

    def undo(self):
        with self._lock:
            return self._m.pop() if self._m else None

    def clear(self):
        with self._lock:
            self._m.clear()

    def measurements(self):
        with self._lock:
            return [dict(m) for m in self._m]

    def __len__(self):
        with self._lock:
            return len(self._m)

    # ---------------- estimate ----------------
    def _solve(self, ms):
        return solve([(m["x"], m["y"]) for m in ms], [m["bearing"] for m in ms], self.sigma_deg)

    def estimate(self):
        """Estimate from all recordings, or None while fewer than min_measurements exist (lazy start)."""
        ms = self.measurements()
        n = len(ms)
        if n < self.min_n:
            return None
        sol = self._solve(ms)
        e = Estimate()
        e.n = n
        if sol is None:
            e.reasons.append("rays are (almost) parallel - move the robot sideways relative to the source direction")
            return e
        e.x, e.y = sol["x"], sol["y"]
        e.cov = sol["cov"]
        ev = np.sort(np.linalg.eigvalsh(sol["cov"]))
        e.sigma_minor_m = float(math.sqrt(max(ev[0], 0.0)))
        e.sigma_m = float(math.sqrt(max(ev[1], 0.0)))
        e.resid_m = [float(v) for v in sol["resid"]]
        e.t_along_m = [float(v) for v in sol["t_along"]]
        e.rms_resid_m = float(math.sqrt(np.mean(np.square(sol["resid"]))))
        e.n_behind = int(sum(1 for t in e.t_along_m if t < -self.behind_tol))

        if n - 1 >= self.min_n:
            prev = self._solve(ms[:-1])
            if prev is not None:
                e.shift_m = float(math.hypot(e.x - prev["x"], e.y - prev["y"]))

        if e.sigma_m > self.sigma_thr:
            e.reasons.append(f"position still uncertain (+-{e.sigma_m:.2f} m > {self.sigma_thr:.2f} m): need more spread-out recordings")
        if e.rms_resid_m > self.resid_thr:
            e.reasons.append(f"bearings disagree (rms residual {e.rms_resid_m:.2f} m > {self.resid_thr:.2f} m)")
        if e.n_behind > 0:
            e.reasons.append(f"{e.n_behind} of {n} bearings point AWAY from the estimate - check DOA_SIGN / DOA_OFFSET_DEG")
        if e.shift_m is not None and e.shift_m > self.shift_thr:
            e.reasons.append(f"estimate moved {e.shift_m:.2f} m with the last recording (> {self.shift_thr:.2f} m)")
        e.converged = not e.reasons
        return e
