"""The pelvis pose from a TORSO rigid body (2026-12-11).

Why: the pelvis markers sit at the table top's height (pelvis ~0.79 m, table top 0.754 m), so the table hides them from the far side's
cameras and the paddle arm covers them from the others. A rigid body on the torso / head, well above the table, is seen far more often.
The policy still needs the PELVIS pose (base_forward_xy, base_target_delta_xy, racket_target_rel_base), and between the two sit the three
waist joints (pelvis -> waist_yaw -> waist_roll -> torso_link, which turns on waist_pitch). With their angles w the model gives
torso_link in the pelvis frame, F(w) = (p_tp, R_tp), and

    R_pelvis = R_torso @ R_tp.T          p_pelvis = p_torso - R_pelvis @ p_tp

The torso pose and w must be of the same instant. Perception stamps the torso with its capture time (on the robot's clock); the robot
reads the joint angles once per policy step (50 Hz). TorsoToPelvis keeps the last second of waist angles and converts each torso sample
with the angles interpolated to its capture time; a sample newer than the newest angles waits for the next step. The waist turns fast in
a swing: at 250 deg/s, 10 ms between the two instants is 2.5 deg of pelvis heading (version-0 heading sweep: the policy loses ~1 point
at 2 deg, ~4 at 4 deg).

The torso pose must be torso_link's: Motive's rigid body with its mount applied (TableFrame.torso_mount(): the rotation / pivot from
the rigid body to torso_link, scripts/deploy/torso_calibration.py).
"""

from __future__ import annotations

import bisect
from collections import deque

import numpy as np

from pingpong.deploy.body_fk import BodyFK

TORSO_BODY = "torso_link"


def pelvis_from_torso(p_torso, R_torso, p_tp, R_tp):
    """The pelvis pose from torso_link's pose and torso_link's pose in the pelvis frame (p_tp, R_tp)."""
    R = np.asarray(R_torso, float) @ np.asarray(R_tp, float).T
    return np.asarray(p_torso, float) - R @ np.asarray(p_tp, float), R


class TorsoToPelvis:
    """Torso samples (capture time, torso_link pose) + the joint angles of every policy step -> pelvis samples (capture time, pose).

        tp = TorsoToPelvis(joint_names)        # the policy's joint order
        tp.add_torso(t, pos, R)                # every perception message with the torso (any time)
        tp.add_q(now, q)                       # every policy step, the joint angles read now
        for t, pos, R, w in tp.flush(): ...    # the samples whose instant the angles now cover (w: the waist angles used)
    """

    def __init__(self, joint_names, q_age=0.0, keep=1.0, max_pending=256, mjcf=None):
        """q_age: s by which the joint angles handed to add_q are older than the time given with them (the robot's read of its
        latest motor state); keep: s of waist angles kept; max_pending: torso samples held at most while no angles cover them."""
        self.fk = BodyFK([TORSO_BODY], mjcf)
        self.waist = self.fk.joints(TORSO_BODY)  # pelvis -> torso_link: waist_yaw, waist_roll, waist_pitch
        names = list(joint_names)
        missing = [j for j in self.waist if j not in names]
        if missing:
            raise ValueError(f"the joint names have no {missing}: the torso's pose cannot be turned into the pelvis's")
        self.idx = np.array([names.index(j) for j in self.waist])
        self.q_age, self.keep, self.max_pending = float(q_age), float(keep), int(max_pending)
        self.reset()

    def reset(self):
        self.qt, self.qv = [], []  # times and waist angles of the latest steps
        self.pending = deque()  # (t, pos, R, extra) torso samples waiting for angles at their time
        self.n_in = self.n_out = 0
        self.n_old = 0  # converted with the oldest angles kept (a sample older than the buffer)
        self.n_dropped = 0  # left out: too many waiting (no joint angles coming)

    def torso_in_pelvis(self, w):
        """torso_link's pose in the pelvis frame for waist angles w (self.waist order, rad)."""
        return self.fk.pose(TORSO_BODY, dict(zip(self.waist, (float(v) for v in w))))

    def pelvis(self, pos, R, w):
        """The pelvis pose for a torso_link pose and waist angles w."""
        return pelvis_from_torso(pos, R, *self.torso_in_pelvis(w))

    def add_q(self, t, q):
        """The joint angles (the policy's joint order) read at time t."""
        t = float(t) - self.q_age
        w = np.asarray(q, float)[self.idx].copy()
        if self.qt and t <= self.qt[-1] + 1e-9:
            if t < self.qt[-1] - 0.5:  # the clock went back (a new simulation): start afresh
                self.qt, self.qv = [], []
            elif t >= self.qt[-1] - 1e-9:  # the same step again: the newer reading wins
                self.qv[-1] = w
                return
            else:  # out of order: the newer one is kept
                return
        self.qt.append(t)
        self.qv.append(w)
        while len(self.qt) > 2 and self.qt[1] < t - self.keep:
            self.qt.pop(0)
            self.qv.pop(0)

    def waist_at(self, t):
        """The waist angles at time t, interpolated between the steps around it; None when t is after the newest step (wait)."""
        qt = self.qt
        if not qt or t > qt[-1] + 1e-9:
            return None
        if t <= qt[0]:
            if t < qt[0] - 1e-9:
                self.n_old += 1
            return self.qv[0]
        i = bisect.bisect_left(qt, t)  # qt[i - 1] < t <= qt[i]
        a = (t - qt[i - 1]) / (qt[i] - qt[i - 1])
        return self.qv[i - 1] + a * (self.qv[i] - self.qv[i - 1])

    def add_torso(self, t, pos, R, extra=None):
        """One torso_link sample (capture time, table-frame pose); `extra` is handed back with it by flush()."""
        self.n_in += 1
        self.pending.append((float(t), np.asarray(pos, float), np.asarray(R, float), extra))
        while len(self.pending) > self.max_pending:
            self.pending.popleft()
            self.n_dropped += 1

    def flush(self, with_extra=False):
        """The waiting samples the joint angles now cover, in time order: [(t, pelvis position, pelvis rotation, waist angles)]
        (+ extra as a fifth item with with_extra)."""
        out, keep = [], deque()
        for s in self.pending:
            w = self.waist_at(s[0])
            if w is None:
                keep.append(s)
                continue
            pos, R = self.pelvis(s[1], s[2], w)
            out.append((s[0], pos, R, w, s[3]) if with_extra else (s[0], pos, R, w))
        self.pending = keep
        self.n_out += len(out)
        out.sort(key=lambda r: r[0])
        return out
