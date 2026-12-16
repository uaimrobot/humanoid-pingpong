"""The ball as the viewer draws it: one steady ball instead of the raw centre of every frame (2026-12-16). For the eyes only: the robots get the
raw centres, because their own estimator fits a whole flight (air drag, spin, the bounce) through them, which is better than any smoothing
before it (200 simulated flights: the same predicted arrival from smoothed and raw centres).

A stickered ball's centre scatters by several mm from frame to frame (the lab: 6-9 mm per axis): other stickers are seen in every frame, and a
sticker's own position is a few mm off. What steadies it here:
    flying at a robot     ball_tracker.BallTracker: a Kalman filter with the ball's flight and bounce; it goes on through missed frames
    anything else         a straight line through the last frames: 0.1 s of them while it moves, up to 0.5 s while it is (almost) still
The ball stays in the picture for HOLD s without a sample (still: longer), so that it does not blink.

    pic = BallPicture([perception of each robot])
    b = pic.step(t)        # after every robot's Perception.process(frame): None or dict(robot, p (that robot's table frame), shot, k, jitter)

k: stickers per frame, averaged; jitter: m, how far the raw centres of a still ball scatter about their line (rms, 3D), None while it moves: put
the ball on the table to read it.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from pingpong.deploy.ball_tracker import BallTracker

LONG, SHORT = 0.5, 0.1  # s of samples behind the line: still, moving
STILL, MOVING = 0.15, 0.5  # m/s: slower counts as still, faster as moving; between them the window shrinks
REST = 0.03  # m/s over the long window: it does not move at all
FLY_ON = 0.2  # s without a sample a ball in a shot is drawn flying on by the filter alone
HOLD = 0.12  # s without a sample a moving ball stays in the picture (a still one: LONG)
OFF = 0.08  # m: a filter farther from the robot's newest sample starts again (the ball was hit, or bounced off something)
JUMP = 0.15  # m: a candidate farther from where the ball should be is not this ball


def line(T, P, t):
    """The straight line through the samples P at times T, by least squares: its point at time t and its slope."""
    c = T - T.mean()
    v = c @ P / max(float(c @ c), 1e-12) if len(T) > 1 else np.zeros(3)
    return P.mean(axis=0) + (t - T.mean()) * v, v


class BallPicture:
    def __init__(self, percs):
        self.percs = list(percs)
        self.trackers = [BallTracker(p.ball) for p in self.percs]
        self.shots, self.seen = [None] * len(self.percs), [-np.inf] * len(self.percs)  # the shot each tracker follows, its last sample's time
        self.S = deque()  # [(t, centre, stickers)] of the ball outside a shot, the first robot's frame
        self.n_far = 0

    def step(self, t):
        for i, (p, trk) in enumerate(zip(self.percs, self.trackers)):
            if not p.det.shot or p.shot_id != self.shots[i]:  # (every robot's, also while the ball flies at another one)
                trk.stop()
                self.shots[i] = p.shot_id
        flying = [i for i, p in enumerate(self.percs) if p.det.shot and p.det.track]
        for i in sorted(flying, key=lambda i: (self.percs[i].det.track[-1][0], self.percs[i].det.t_origin), reverse=True):
            b = self._flight(i, t)
            if b is not None:
                self.S.clear()
                return b
        return self._loose(t)

    def _flight(self, i, t):
        """The ball of robot i's shot by its filter; None when the filter has had no sample for FLY_ON s."""
        p, trk = self.percs[i], self.trackers[i]
        (ts, last), k = p.det.track[-1][:2], 0
        if trk.active:
            r = trk.step(t, p.last_points, p.last_candidates[0])
            k = r.k
            if r.status != "coast":
                self.seen[i] = t
            if t - self.seen[i] > FLY_ON or (ts == t and np.linalg.norm(last - trk.x[:3]) > OFF):  # lost, or not where the robot's samples are
                trk.stop()
        if not trk.active and t - ts < 0.5 * HOLD:
            trk.start([s[:2] for s in p.det.track[-12:]])
            self.seen[i], k = ts, p.last_ball_k
        return dict(robot=i, p=trk.x[:3].copy(), shot=True, k=float(k), jitter=None) if trk.active else None

    def _loose(self, t):
        """A ball in a hand, on the table, on its way back: the candidate that goes on where the ball was."""
        C, K = self.percs[0].last_candidates
        S = self.S
        if S and t - S[0][0] < 0.0:
            S.clear()  # (the clock went back)
        if len(C):
            j = 0
            if S:
                d = np.linalg.norm(C - self._at(t)[0], axis=1)
                j = int(np.argmin(d))
                if d[j] > JUMP:  # another ball, or it was thrown: after three frames it is the ball
                    self.n_far += 1
                    j = None if self.n_far < 3 else j
                    if j is not None:
                        S.clear()
            if j is not None:
                S.append((t, C[j], int(K[j])))
                self.n_far = 0
        while S and t - S[0][0] > LONG:
            S.popleft()
        if not S:
            return None
        p, speed, n = self._at(t)
        if t - S[-1][0] > (HOLD if speed > STILL else LONG):
            return None
        jitter = None
        if speed < STILL and len(S) >= 20 and S[-1][0] - S[0][0] > 0.6 * LONG:
            T, P = np.array([s[0] for s in S]), np.array([s[1] for s in S])
            a, v = line(T, P, T.mean())
            jitter = float(np.sqrt(np.mean(np.sum((P - a - (T - T.mean())[:, None] * v) ** 2, axis=1))))
        return dict(robot=0, p=p, shot=False, k=float(np.mean([s[2] for s in S])), jitter=jitter)

    def _at(self, t):
        """Where the ball is at time t, its speed, and how many samples that is made from."""
        T, P = np.array([s[0] for s in self.S]), np.array([s[1] for s in self.S])
        last = T > T[-1] - SHORT
        if last.sum() < 4:
            return P[-1], MOVING, 1
        speed = float(np.linalg.norm(line(T[last], P[last], t)[1]))
        w = SHORT + (LONG - SHORT) * float(np.clip((MOVING - speed) / (MOVING - STILL), 0.0, 1.0))
        use = T > T[-1] - w
        x, v = line(T[use], P[use], min(t, T[-1] + SHORT))
        if w == LONG and np.linalg.norm(v) < REST:  # it lies there: the mean, twice as steady as the line's end
            x = P[use].mean(axis=0)
        return x, speed, int(use.sum())
