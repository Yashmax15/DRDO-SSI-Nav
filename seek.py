"""seek.py - the source-seeking behaviour of gcc_phat_6pair_sim.py (Localiser + Robot.run), without the simulator.

Frame: the Pico odometry frame (x forward, y left, bearings in degrees CCW from +x).

The robot object passed in must provide:
    pose()                    -> (x, y, heading_deg)
    listen()                  -> world bearing of the source (deg CCW), or None if the capture was unusable.
                                 Only called while the robot is stopped.
    drive(goal, tol_m)        -> (metres_moved, result)   result: "arrived" | "abort:<why>"
    obstacle_points()         -> (n, 2) array of cells currently believed occupied
    say(text)
and may raise Cancelled at any point.

Differences from the simulator:
  * path planning / obstacle avoidance is done by the Pico (ultrasonics), not by A* here;
  * the robot triangulates until the estimate CONVERGES and only then drives to the source;
  * the robot stops STANDOFF_M short of the source (the speaker is itself an obstacle).
"""
import math

import numpy as np

STANDOFF_M = 0.35        # robot centre -> estimated source when "arrived"
MAX_READS = 30
MAX_BAD_IN_ROW = 3
GOAL_CLEAR_M = 0.30      # goals closer than this to a mapped obstacle are skipped
FAILED_RADIUS_M = 0.50   # never aim this close to a checkpoint that could not be reached
NEW_VIEW_M = 0.30        # a failed drive shorter than this gives no new viewpoint
MAX_STUCK = 6
MAX_APPROACHES = 3
MAX_SIDES = 3            # failed parking spots per approach before repositioning
CONFIRM_MASS = 0.60      # close-up confirmation: the estimate must still hold this much probability


class Cancelled(Exception):
    pass


def ang_err(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


class Localiser:
    """Probability of the source being in each 5 cm cell. Tolerates wild bearings. (Same numbers as the sim.)"""
    SIGMA, P_BAD, RADIUS, MASS, RES = 8.0, 0.15, 0.4, 0.90, 0.05

    def __init__(self, area):
        x0, x1, y0, y1 = area
        self.X, self.Y = np.meshgrid(np.arange(x0 + self.RES / 2, x1, self.RES),
                                     np.arange(y0 + self.RES / 2, y1, self.RES), indexing="ij")
        self.logp = np.zeros_like(self.X)
        self.history, self.n, self.mass = [], 0, 0.0
        self.est, self.sigma = None, float("inf")

    def update(self, pos, bearing_deg):
        err = ang_err(np.degrees(np.arctan2(self.Y - pos[1], self.X - pos[0])), bearing_deg)
        good = np.exp(-0.5 * (err / self.SIGMA) ** 2) / (self.SIGMA * np.sqrt(2 * np.pi))
        self.logp += np.log((1 - self.P_BAD) * good + self.P_BAD / 360)
        self.logp -= self.logp.max()
        self.n += 1
        p = np.exp(self.logp)
        p /= p.sum()
        i = np.unravel_index(np.argmax(p), p.shape)
        near = np.hypot(self.X - self.X[i], self.Y - self.Y[i]) < self.RADIUS
        self.mass = float(p[near].sum())
        q = p[near] / self.mass
        self.est = np.array([(q * self.X[near]).sum(), (q * self.Y[near]).sum()])
        self.sigma = float(np.sqrt((q * ((self.X[near] - self.est[0]) ** 2 + (self.Y[near] - self.est[1]) ** 2)).sum()))
        self.history.append(self.est)

    @property
    def converged(self):
        h = self.history
        return (self.n >= 4 and self.mass >= self.MASS
                and max(np.linalg.norm(h[-1] - q) for q in h[-3:]) < 0.25)


class Seeker:
    """1. TRIANGULATE: listen, move to a new checkpoint, listen ... until the estimate converges. The robot does not
          head for the source before that. A checkpoint that cannot be reached is remembered and not tried again.
       2. APPROACH: drive to a point STANDOFF_M from the source (another side of it if the first is unreachable),
          then listen once more to confirm."""

    def __init__(self, robot, area, seed=None, on_reading=None):
        self.bot, self.area = robot, area
        self.loc = Localiser(area)
        self.on_reading = on_reading
        self.failed = []          # checkpoints the Pico could not reach
        self.listened = []        # places already listened from
        self.side = 1

    def _inside(self, p, margin=0.2):
        x0, x1, y0, y1 = self.area
        return x0 + margin < p[0] < x1 - margin and y0 + margin < p[1] < y1 - margin

    def _pos(self):
        return np.array(self.bot.pose()[:2])

    def _usable(self, goal, straight_from=None):
        """Not outside the area, not on a mapped obstacle, not near a checkpoint that already failed."""
        if not self._inside(goal) or any(np.linalg.norm(goal - f) < FAILED_RADIUS_M for f in self.failed):
            return False
        pts = self.bot.obstacle_points()
        if not len(pts):
            return True
        samples = goal[None, :]
        if straight_from is not None:
            samples = straight_from + (goal - straight_from) * np.linspace(0.3, 1.0, 12)[:, None]
        return np.min(np.hypot(*(samples[:, None, :] - pts[None, :, :]).transpose(2, 0, 1))) > GOAL_CLEAR_M

    def listen(self):
        for _ in range(MAX_BAD_IN_ROW):
            bearing = self.bot.listen()
            if bearing is not None:
                pos = self._pos()
                self.loc.update(pos, bearing)
                self.listened.append(pos)
                self.bot.say(f"Reading #{self.loc.n}: bearing {bearing:.0f}°, estimate "
                             f"({self.loc.est[0]:.2f}, {self.loc.est[1]:.2f}), confidence {100 * self.loc.mass:.0f}%")
                if self.on_reading:
                    self.on_reading(self, pos, bearing)
                return bearing
        raise RuntimeError(f"{MAX_BAD_IN_ROW} unusable recordings in a row (check the mic board)")

    def next_checkpoint(self, bearing):
        """Off to the side of the last bearing (that widens the triangulation). First choice has a clear straight
        line and is a new viewpoint; later passes relax those (the Pico can drive round things)."""
        pos = self._pos()
        options = [(s * self.side * a, d) for a in (65, 40, 100, 140) for d in (1.2, 0.8) for s in (1, -1)]
        options += [(180, 1.0), (0, 0.8), (180, 0.6)]
        self.side = -self.side
        for straight, fresh in ((True, True), (False, True), (False, False)):
            for off, dist in options:
                h = math.radians(bearing + off)
                goal = pos + dist * np.array([math.cos(h), math.sin(h)])
                if fresh and any(np.linalg.norm(goal - q) < 0.35 for q in self.listened):
                    continue
                if self.loc.mass >= 0.3 and np.linalg.norm(goal - self.loc.est) < 0.5:
                    continue                                  # the speaker itself is probably there
                if self._usable(goal, pos if straight else None):
                    return goal
        return None

    def triangulate(self, bearing):
        stuck = 0
        while not self.loc.converged and self.loc.n < MAX_READS:
            goal = self.next_checkpoint(bearing)
            if goal is None:
                if not self.failed:
                    raise RuntimeError("no free checkpoint anywhere around the robot")
                self.bot.say("Every checkpoint around has failed once; allowing them again")
                self.failed.clear()
                continue
            moved, result = self.bot.drive((float(goal[0]), float(goal[1])))
            if result != "arrived":
                self.failed.append(goal)
                self.bot.say(f"Checkpoint ({goal[0]:.2f}, {goal[1]:.2f}) unreachable ({result[6:]}); choosing another")
                if moved < NEW_VIEW_M:                        # same spot as before: a new reading adds nothing
                    stuck += 1
                    if stuck >= MAX_STUCK:
                        raise RuntimeError(f"{MAX_STUCK} checkpoints in a row unreachable: is the robot boxed in?")
                    continue
            stuck = 0
            bearing = self.listen()
        return bearing

    def _close(self, result="arrived"):
        d = np.linalg.norm(self._pos() - self.loc.est)
        return d < STANDOFF_M + 0.15 or (result.startswith("abort:goal_blocked") and d < STANDOFF_M + 0.35)

    def approach(self):
        """Drive next to the estimate and confirm. Returns (reached, last_bearing); last_bearing is None when no
        side of the source could be reached."""
        est, pos = self.loc.est.copy(), self._pos()
        base = math.atan2(pos[1] - est[1], pos[0] - est[0])        # the side the robot is on now
        self.bot.say(f"Converged: driving to the source at ({est[0]:.2f}, {est[1]:.2f})")
        result, fails = "arrived", 0
        if not self._close():
            for off in (0, 40, -40, 80, -80, 125, -125, 180):
                a = base + math.radians(off)
                goal = est + STANDOFF_M * np.array([math.cos(a), math.sin(a)])
                if not self._inside(goal, 0.0):
                    continue          # no obstacle-map filter here: the speaker is in the map; the Pico judges
                _moved, result = self.bot.drive((float(goal[0]), float(goal[1])), 0.08)
                if self._close(result):
                    break
                self.bot.say(f"Cannot reach that side of the source ({result[6:]})")
                fails += 1
                if fails >= MAX_SIDES:
                    return False, None
            else:
                return False, None
        bearing = self.listen()                                    # confirm from close up
        return self.loc.mass >= CONFIRM_MASS and self._close(result), bearing

    def run(self):
        """Returns dict(ok, est, reads)."""
        bearing = self.listen()
        for _attempt in range(MAX_APPROACHES):
            bearing = self.triangulate(bearing)
            if not self.loc.converged:
                break
            reached, new_bearing = self.approach()
            if reached:
                return dict(ok=True, est=self.loc.est, reads=self.loc.n)
            if new_bearing is None:                               # no side worked: come at it from elsewhere
                self.bot.say("No side of the source reachable from here; repositioning")
                goal = self.next_checkpoint(bearing)
                if goal is None:
                    break
                self.bot.drive((float(goal[0]), float(goal[1])))
                new_bearing = self.listen()
            bearing = new_bearing
        return dict(ok=False, est=self.loc.est, reads=self.loc.n)
