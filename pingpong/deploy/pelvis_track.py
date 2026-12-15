"""The pelvis pose the player uses: capture-stamped mocap samples (table frame) -> the pose at `now`. Moved out of runtime.py unchanged
(2026-12-11) so the MuJoCo tests run the robot's code: the gate against Motive's bad solves (pelvis_gate.py), the latest samples, and
the velocity fit that carries the latest pose forward to `now`."""

from __future__ import annotations

import numpy as np

from pingpong.deploy.pelvis_gate import PelvisGate


class PelvisTrack:
    def __init__(self, cfg):
        """cfg: a RuntimeConfig (pelvis_gate, pelvis_fit_n, pelvis_extrapolate, pelvis_max_ahead; read at each call)."""
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.latest = None  # (position, rotation, capture time) in the table frame
        self.hist = []  # [(t, position, yaw)] of the latest samples (yaw unwrapped)
        self.gate = PelvisGate()

    def add(self, t, pos, R):
        """One pelvis sample. False: the gate left it out."""
        pos, R = np.asarray(pos, float), np.asarray(R, float)
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        if self.cfg.pelvis_gate and not self.gate.accept(t, pos, yaw):
            return False
        self.latest = (pos, R, t)
        if self.hist:
            yaw = self.hist[-1][2] + (yaw - self.hist[-1][2] + np.pi) % (2 * np.pi) - np.pi  # unwrapped
        self.hist = (self.hist + [(t, pos, yaw)])[-self.cfg.pelvis_fit_n:]
        return True

    def age(self, now):
        return np.inf if self.latest is None else now - self.latest[2]

    def now(self, now):
        """The pelvis pose at `now` (position, rotation) in the table frame: the latest sample carried forward from its capture time at
        the velocity (and yaw rate) fitted to the latest samples. The policy was trained on the pose NOW; a mocap pose is 10-30 ms
        old, which on a stepping robot is centimetres."""
        pos, R, t_p = self.latest
        h = self.hist
        ahead = min(max(now - t_p, 0.0), self.cfg.pelvis_max_ahead)
        if not self.cfg.pelvis_extrapolate or len(h) < 3 or ahead <= 0.0:
            return pos, R
        ts = np.array([x[0] for x in h]) - h[-1][0]
        A = np.stack([np.ones_like(ts), ts], 1)
        coef = np.linalg.lstsq(A, np.array([np.append(x[1], x[2]) for x in h]), rcond=None)[0]  # rows: offset, rate (x, y, z, yaw)
        v, w = coef[1][:3], coef[1][3]
        c, s_ = np.cos(w * ahead), np.sin(w * ahead)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        return pos + v * ahead, Rz @ R
