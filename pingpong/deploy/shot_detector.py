"""Which mocap samples are an incoming ball, and when a shot starts and ends. The simulator knows the opponent's hit; a robot sees
only unlabeled markers, so this decides from the samples alone. Table frame (x toward the opponent, z up), seconds on the
control computer's clock.

Per mocap frame call `update(t_capture, candidates)` with the frame's unlabeled marker positions (n, 3) (the pelvis rigid body's
markers are already labeled and not among them). It returns events:
    ("start", t_origin, [(t, pos), ...])   a shot began; the samples seen since its first (the origin is the first one's time)
    ("sample", t, pos)                     the next sample of the tracked ball
    ("end", reason, t)                     the shot is over: "turned" (the ball leaves toward the opponent: our hit), "lost" (no
                                           marker near the predicted position for max_gap s), "floor", "behind" (past the robot),
                                           "timeout", "stalled"

Rules (thresholds are the simulator's launch statistics: balls leave at x 3.35-3.75 m with x speed -2.4 to -15.6 m/s):
  * every marker beyond `start_x` inside the play volume starts a candidate path (up to `max_paths`); a path that stops moving
    (a stand, a table marker) or loses its marker is dropped; one becomes a shot after `confirm` samples whose mean x velocity is
    below -`min_speed` (a ball coming at the robot) along a straight line (every sample within `line_tol` of the fit), starting at
    its first sample. A path that fails this loses its oldest sample and keeps at most its newest `confirm` + 1 (the cap since
    2026-12-29: before, it lost only the oldest one while it gained one per frame, so it never got short again): a path that grew
    while the ball moved slowly in the thrower's hand stayed 7-12 samples long, the hand's arc and gravity bent those samples 10-20 mm
    off a line until its first one was past `start_x`, and the shot never started - 16 of the 118 throws of the 2026-12-29 lab
    recordings were never told to the robot. All lab recordings 2026-12-21..29 replayed (463 throws): told 435 -> 461, ~65 ms earlier
    (median 467 -> 533 ms before the bounce, 10th percentile 267 -> 408 ms), starts that were no throw 108 -> 118 (a ball moving in
    the thrower's hand; the robot swung at none of those on 2026-12-29). A cap of `confirm` - 1 told as many but made 149 of those.
  * the tracked ball is the marker nearest the position extrapolated at the last velocity, within `gate` m + `gate_speed` x speed
    x dt; other markers (reflections, a hand, the table markers if left on) are ignored while a ball is tracked.
    Two guesses of where it is, and a marker counts when it is inside either one's gate (nearest relative to the gate wins):
      quick   the last sample + the velocity of the last 3 samples: follows the bounce and our hit at once;
      steady  a line fit (gravity taken out) over the last `fit_window` s: one sample a few cm off barely moves it.
    The quick guess alone lost balls the cameras still saw (the 2026-12-21/22 lab recordings: 16 of 60 balls before the robot, 6 of
    13 in one 120 Hz run; with both guesses 6 and 1): 3 samples at 120 Hz are 17 ms, so one 2-sticker centre 2-4 cm off turns the
    velocity around, the guess runs away from the ball and the gate never takes it again. The steady guess alone lags at the bounce
    and the hit. fit_window=0: the quick one only.
  * after a shot ends no new one starts for `cooldown` s, and a ball leaving toward the opponent never starts one. 0.5 s since 2026-12-15
    (0.8 before): in the MuJoCo self-rallies the opponent hits 0.58 (1st percentile) / 0.90 (median) s after our strike, so with 0.8 s 4 of
    10 balls were told late (logs/two_robots/rally_intervals.py). Not shorter: the player drops a ball whose START comes while its own
    swing still plays, up to 0.52 s after the strike (logs/two_robots/pause_length.py: with 0.5 s the earliest START comes 0.56 s after it).
  * weak candidates (`update(t, P, weak)`: a stickered ball seen with fewer stickers than a sample needs, its centre 1-2 cm off)
    may extend a path and the tracked ball - bridging the frames a thin camera coverage loses - but a path needs `min_strong`
    good samples to become a shot, its straight-line check allows them `weak_tol`, and "turned" looks at the good samples only;
    events carry the flag: ("sample", t, pos, weak), ("start", t_origin, pts, weak flags).
  * "turned": the x velocity fitted to the samples of the last `turn_window` s (at least 4) above `turn_speed`, and the ball `turn_dist`
    back from its nearest point to the robot. (Until 2026-11-02 the velocity of the last 3 samples: with the lab's ~6 mm ball noise
    that is +-0.5 m/s, and slow balls rising after the bounce were taken as hit - which also stops the plans.)
"""

from __future__ import annotations

import numpy as np


class ShotDetector:
    def __init__(self, start_x=2.0, min_speed=1.5, confirm=4, gate=0.06, gate_speed=1.5, max_gap=0.10, cooldown=0.5, timeout=2.5,
                 turn_speed=1.0, max_paths=8, line_tol=0.006, median_frac=0.5, stall_speed=0.3, stall_n=8, floor_z=0.05, behind_x=-0.6, volume=((-0.6, 4.5), (-1.6, 1.6), (0.0, 2.6)),
                 pending_miss=1, turn_window=0.05, turn_dist=0.03, stall_spread=0.02, weak_tol=0.03, min_strong=2, fit_window=0.06,
                 gravity=9.81):
        self.start_x, self.min_speed, self.confirm = start_x, min_speed, confirm
        self.gate, self.gate_speed, self.max_gap = gate, gate_speed, max_gap
        self.cooldown, self.timeout, self.turn_speed, self.max_paths = cooldown, timeout, turn_speed, max_paths
        self.line_tol, self.median_frac, self.stall_speed, self.stall_n = line_tol, median_frac, stall_speed, stall_n
        self.floor_z, self.behind_x, self.volume = floor_z, behind_x, np.asarray(volume, float)
        self.pending_miss = pending_miss  # frames in a row a candidate path may go without its marker before it is dropped
        self.turn_window, self.turn_dist, self.stall_spread = turn_window, turn_dist, stall_spread
        self.weak_tol, self.min_strong = weak_tol, min_strong
        self.fit_window, self.gravity = fit_window, gravity  # the tracked ball's steady guess (s of samples; 0: off), m/s^2
        self.reset()

    def reset(self):
        self.shot = False
        self.track = []  # [(t, pos)] of the tracked ball (during a shot)
        self.track_weak = []  # ... and whether each was a weak candidate
        self.pending = []  # before a shot: candidate paths [{"pts": [(t, pos)], "miss": n}] (a ball, a hand, a static marker, ...)
        self.t_origin = None
        self.quiet_until = -np.inf
        self.last_seen = -np.inf

    # ---- helpers ----------------------------------------------------------------------------------------------------------
    def _inside(self, P):
        lo, hi = self.volume[:, 0], self.volume[:, 1]
        return np.all((P >= lo) & (P <= hi), axis=1)

    @staticmethod
    def _vel(tr, k=3):
        tr = tr[-k:]
        if len(tr) < 2:
            return None
        dt = tr[-1][0] - tr[0][0]
        return (tr[-1][1] - tr[0][1]) / dt if dt > 1e-6 else None

    def _turned(self, t):
        """The ball leaves toward the opponent: its x velocity over the last turn_window s (a line fit) above turn_speed, and it is
        turn_dist back from its nearest point to the robot."""
        rec = [(tt, p[0]) for (tt, p), w in zip(self.track, self.track_weak) if not w and tt >= t - self.turn_window - 1e-9]
        if len(rec) < 4:
            return False
        ts, xs = np.array(rec).T
        vx = np.polyfit(ts - ts[-1], xs, 1)[0]
        return vx > self.turn_speed and xs[-1] - min(p[0] for _, p in self.track) > self.turn_dist

    def _velocity(self, k=3):
        return self._vel(self.track, k)

    def _extrapolate(self, tr, t):
        """Where the samples `tr` (a list of (t, pos)) put the marker at t, at the velocity of their last 3, and the gate around it."""
        v = self._vel(tr)
        t1, p1 = tr[-1]
        dt = t - t1
        pred = p1 + (v * dt if v is not None else 0.0)
        gate = self.gate + (self.gate_speed * np.linalg.norm(v) * dt if v is not None else 0.0)
        if v is None:  # no velocity yet (a path's first pair): the largest step a ball of the launch speeds can make
            gate = max(gate, 15.0 * dt + self.gate)
        return pred, gate

    def _nearest_to(self, tr, t, P, free=None, pred=None):
        """Index of the marker (among free rows of P) nearest to the position `tr` (a list of (t, pos)) extrapolates to at t,
        within the gate, else None. pred = (position, gate): an outside prediction (ball_tracker.py) in place of the extrapolation."""
        if len(P) == 0:
            return None
        if pred is None:
            pred = self._extrapolate(tr, t)
        d = np.linalg.norm(P - np.asarray(pred[0], float), axis=1)
        if free is not None:
            d = np.where(free, d, np.inf)
        i = int(np.argmin(d))
        return i if d[i] <= pred[1] else None

    def _steady(self, t):
        """The tracked ball's steady guess at t: a line fit, gravity taken out, over the samples of the last fit_window s, and its
        gate; None with fewer than 4 of them, or for a frame not after the last sample (Motive sends some frames out of order)."""
        t1 = self.track[-1][0]
        dt = t - t1
        rec = [(tt, p) for tt, p in self.track if tt >= t1 - self.fit_window - 1e-9]
        if not self.fit_window or dt <= 1e-4 or len(rec) < 4:
            return None
        ts = np.array([q[0] for q in rec]) - t1
        X = np.array([q[1] for q in rec], float)
        X[:, 2] += 0.5 * self.gravity * ts ** 2
        coef = np.linalg.lstsq(np.stack([np.ones_like(ts), ts], 1), X, rcond=None)[0]
        v = coef[1]
        pred = coef[0] + v * dt - np.array([0.0, 0.0, 0.5 * self.gravity * dt * dt])
        return pred, self.gate + self.gate_speed * float(np.linalg.norm(v)) * dt

    def _track_nearest(self, t, P, pred=None):
        """The tracked ball's marker in P: the nearest, relative to the gate, to the quick or the steady guess and inside that gate;
        None if none is. pred: an outside prediction (ball_tracker.py), used alone as before."""
        if pred is not None or len(P) == 0:
            return self._nearest_to(self.track, t, P, pred=pred)
        steady = self._steady(t)
        if steady is None:
            return self._nearest_to(self.track, t, P)
        r = None
        for c, g in (self._extrapolate(self.track, t), steady):
            q = np.linalg.norm(P - c, axis=1) / max(g, 1e-9)
            r = q if r is None else np.minimum(r, q)
        i = int(np.argmin(r))
        return i if r[i] <= 1.0 else None

    # ---- the update -------------------------------------------------------------------------------------------------------
    def update(self, t, candidates, weak=None, pred=None):
        """pred: during a shot, (position, gate) of the tracked ball predicted from outside (perception's ball tracker), which picks
        the ball's candidate in place of the straight-line extrapolation."""
        P = np.asarray(candidates, float).reshape(-1, 3)
        W = np.zeros(len(P), bool) if weak is None else np.asarray(weak, bool).reshape(-1)
        if len(P):
            ins = self._inside(P)
            P, W = P[ins], W[ins]
        ev = []
        if self.shot:
            if t - self.last_seen > self.max_gap:  # no marker near the ball for too long (also when whole frames are missing)
                return [self._end("lost", t)]
            i = self._track_nearest(t, P, pred=pred)
            if i is not None:
                p = P[i]
                self.track.append((t, p))
                self.track_weak.append(bool(W[i]))
                self.last_seen = t
                ev.append(("sample", t, p, bool(W[i])))
                if len(self.track) > self.confirm + 2 and self._turned(t):
                    return ev + [self._end("turned", t)]
                if p[2] < self.floor_z:
                    return ev + [self._end("floor", t)]
                if len(self.track) >= self.stall_n and np.linalg.norm(self._vel(self.track, self.stall_n)) < self.stall_speed:
                    W = np.array([q[1] for q in self.track[-self.stall_n:]])
                    if np.linalg.norm(W - W.mean(0), axis=1).max() < self.stall_spread:  # (a ball turned by a hit has no net velocity
                        return ev + [self._end("stalled", t)]  # for a moment either, but its samples spread out)
                    # a ball does not hang in the air: this is a static marker
                if p[0] < self.behind_x:
                    return ev + [self._end("behind", t)]
            if t - self.t_origin > self.timeout:
                return ev + [self._end("timeout", t)]
            return ev
        if t < self.quiet_until:
            self.pending = []
            return ev
        # before a shot: extend every candidate path with its nearest free marker, start new ones from the markers left over
        free = np.ones(len(P), bool)
        alive = []
        for path in self.pending:
            i = self._nearest_to(path["pts"], t, P, free)
            if i is not None:
                path["pts"].append((t, P[i]))
                path["weak"].append(bool(W[i]))
                path["miss"] = 0
                free[i] = False
            else:
                path["miss"] += 1
            if path["miss"] <= self.pending_miss:
                alive.append(path)
        for i in np.where(free & (P[:, 0] > self.start_x))[0] if len(P) else []:
            if len(alive) < self.max_paths:
                alive.append({"pts": [(t, P[i])], "weak": [bool(W[i])], "miss": 0})
        self.pending = alive
        for path in list(alive):
            pts = path["pts"]
            if len(pts) < self.confirm:
                continue
            ts = np.array([q[0] for q in pts]) - pts[0][0]
            X = np.array([q[1] for q in pts])
            A = np.stack([np.ones_like(ts), ts], 1)
            coef = np.linalg.lstsq(A, X, rcond=None)[0]
            wk = np.array(path["weak"], bool)
            v = coef[1]
            off_line = np.abs(X - A @ coef).max(1) > np.where(wk, self.weak_tol, self.line_tol)
            step_vx = np.diff(X[:, 0]) / np.maximum(np.diff(ts), 1e-6)
            if off_line.any() or np.median(step_vx) > -self.median_frac * self.min_speed:
                # not one straight, steady flight toward the robot: a stray marker that jumped onto a static one looks like a fast
                # start (its one big step) but its other steps are ~0; a ball that left the thrower's hand bends away from the
                # line its slow samples in the hand made - forget the oldest sample, and keep at most confirm + 1 (see the rules)
                keep = min(len(pts) - 1, self.confirm + 1)
                path["pts"], path["weak"] = pts[-keep:], path["weak"][-keep:]
                continue
            if pts[0][1][0] > self.start_x and v[0] < -self.min_speed and (~wk).sum() >= min(self.min_strong, len(wk)):
                self.shot, self.track, self.t_origin, self.last_seen = True, list(pts), pts[0][0], t
                self.track_weak = list(path["weak"])
                self.pending = []
                return ev + [("start", self.t_origin, list(pts), list(path["weak"]))]
            if np.linalg.norm(v) < 0.3 or len(pts) > 3 * self.confirm:  # a static marker, or a slow mover that is no ball
                alive = [x for x in alive if x is not path]
        self.pending = alive
        return ev

    def _end(self, reason, t):
        self.shot, self.track, self.track_weak, self.pending, self.t_origin = False, [], [], [], None
        self.quiet_until = t + self.cooldown
        return ("end", reason, t)
