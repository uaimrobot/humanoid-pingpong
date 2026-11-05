"""Keeps Motive's bad solves of the pelvis rigid body away from the policy. A bad solve lands 10-16 cm from the true pose for a frame or a few
(2026-11-03 shot 7: 164 mm in a step; 2026-11-04 shot 33: 97 mm), which the policy never met in training, and the velocity fit that carries
the pose forward to `now` turns it into much more (one frame at 0.60 m reads 0.44 m 30 ms ahead).

A sample is refused when it is further from the last accepted pose than the pelvis can have moved since; `max_refused` refusals in a row
accept the next sample, so a real jump (the pose really is there) gets through within a few frames, well inside the stale-pose watchdog."""

import numpy as np


class PelvisGate:
    def __init__(self, max_speed=3.0, margin=0.03, max_yaw_rate=8.0, yaw_margin=0.15, max_refused=6):
        self.max_speed, self.margin, self.max_yaw_rate, self.yaw_margin, self.max_refused = max_speed, margin, max_yaw_rate, yaw_margin, max_refused
        self.last = None  # (time, position, yaw) of the last accepted sample
        self.n_refused = self.n_refused_total = self.n_forced = 0

    def accept(self, t, pos, yaw):
        """One pelvis sample. True: use it. False: a bad solve, leave it out."""
        if self.last is not None and self.n_refused < self.max_refused:
            t0, p0, y0 = self.last
            dt = max(t - t0, 0.0)
            dyaw = abs((yaw - y0 + np.pi) % (2 * np.pi) - np.pi)
            if np.linalg.norm(pos - p0) > self.margin + self.max_speed * dt or dyaw > self.yaw_margin + self.max_yaw_rate * dt:
                self.n_refused += 1
                self.n_refused_total += 1
                return False
        if self.n_refused >= self.max_refused:
            self.n_forced += 1
        self.n_refused = 0
        self.last = (t, np.array(pos, float), float(yaw))
        return True
