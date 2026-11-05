"""A predicted ball centre for the marker fit: an opt-in tracker that perception runs while the shot detector follows a ball
(Perception(ball_prior="assist" | "feed"), run_perception.py --ball-prior). Numpy only: the perception computer has no numba.

Why: BallMarkers fits every frame on its own. With 1-2 stickers the centre can lie anywhere on a circle, and the fit takes the point
nearest a guess below the markers' mean (1-2 cm off, so it is not sent); with 3 it picks one of the two mirror solutions by the same
guess. A ball that is being followed has a predicted centre, which is a much better guess than that.

    trk = BallTracker(markers, sigma=0.0085)    # markers: the BallMarkers; sigma: m per axis of one sticker marker
    trk.start(samples)                          # [(t, pos)]: the shot detector's first samples (its "start" event)
    res = trk.step(t, P, strong)                # every later frame of the shot: capture time, the frame's markers (table frame) and
                                                # its strong ball candidates (for reacquisition) -> TrackStep
    trk.stop()
    trk.bounces                                 # the table bounces the predictions went through (capture times): known from the
                                                # first frame after the bounce, a frame or two before the trajectory estimator's own

State x = (p, v, b) in the table frame: the centre, its velocity, and an UNMODELLED ACCELERATION b (the Magnus force of the unknown
spin, the drag model's error), with covariance P: an extended Kalman filter.
  predict  to the frame's capture time: gravity + quadratic drag (ball.yaml, as the estimator) + b, RK2 in <= 2 ms substeps; b is a
           random walk. A table bounce on the way applies the table's contact model (the estimator's, Nakashima) with the spin across
           the velocity that b implies (Magnus a = k_m w x v, so w_perp = v x b / (k_m |v|^2)); b becomes the new spin's Magnus, and the
           velocity and b uncertainties widen by the bounce model's error (a filter that kept the pre-bounce velocity would pull the
           estimate the wrong way).
  gate     a marker belongs to the ball when its distance to the predicted centre is within `gate_sigma` innovation standard
           deviations of the radius: |(|m - c_pred| - r)| <= gate_sigma sqrt(sigma^2 + u^T P_pp u), u the direction to it.
  update   BallMarkers.fit_prior on the gated markers: the MAP centre of
               sum_i (|m_i - c| - r)^2 / sigma^2 + (c - c_pred)^T P_pp^-1 (c - c_pred)
           (markers far off the sphere are dropped as ghosts). Only the centre is measured, so the MAP centre and its covariance
           condition the whole state (Gaussian conditioning, given the linearised fit).
What a frame gives, by what it shows:
  3+ stickers, spread    a strong correction, and also the STICKERS-ONLY fit (no prior; started at the prediction, so the right mirror
                         solution comes out), `sample`: an independent measurement, given when its geometry is good (the smallest
                         eigenvalue of the stickers' J^T J at least `geo_min`: three stickers near one great circle leave the centre loose,
                         whatever their count)
  1-2 stickers, or 3+ loose    a partial correction, held by the prediction (`centre` only)
  none                   the prediction alone; the uncertainty grows
  far from prediction    not associated; after `reacquire_after` frames without one, a strong candidate within `reacquire_radius`
                         restarts the position there

Do not feed `centre` to the trajectory estimator as an independent measurement: it carries the earlier frames' information already
(Perception's "feed" mode does, as the comparison case). "assist" sends `sample` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pingpong import config

UP = np.array([0.0, 0.0, 1.0])
I3 = np.eye(3)


def flight_constants():
    """The flight and table-contact constants of ball.yaml / table.yaml, as the estimator and planner use them (FastPlanner.C), table
    frame (the table's centre at near_edge_x + length / 2)."""
    B, T = config.ball(), config.table()["table"]
    r, m = B["ball"]["diameter"] / 2.0, B["ball"]["mass"]
    A = math.pi * r * r
    return dict(kd=0.5 * B["air_density"] * A * B["ball"]["drag_coeff"] / m, km=0.5 * B["air_density"] * A * r * B["ball"]["magnus_coeff"] / m,
                g=B["gravity"], r=r, m=m, inertia=2.0 / 3.0 * m * r * r, cx=T["near_edge_x"] + T["length"] / 2.0, cy=T["center_y"],
                top=T["height"], length=T["length"], width=T["width"], e=T["restitution"], mu=T["friction"])


def impact(v, w, n, e, mu, m, r, inertia):
    """The ball's velocity and spin after an impact on a fixed surface of normal n (fast_planner._impact: grip or slide, Nakashima)."""
    jn = max(-(1.0 + e) * m * float(v @ n), 0.0)
    rn = -r * n
    u = v + np.cross(w, rn)
    ut = u - float(u @ n) * n
    j_grip = -ut * (m / (1.0 + m * r * r / inertia))
    j_slide = -mu * jn * ut / max(float(np.linalg.norm(ut)), 1e-9)
    jt = j_grip if np.linalg.norm(j_grip) <= mu * jn else j_slide
    return v + (jn * n + jt) / m, w + np.cross(rn, jt) / inertia


@dataclass
class TrackStep:
    pred: np.ndarray  # the predicted centre at this frame (table frame)
    centre: np.ndarray | None = None  # the posterior centre (None: no marker associated; the prediction stands)
    sample: np.ndarray | None = None  # the stickers-only centre of a strong frame (3+ stickers, good geometry), else None
    k: int = 0  # markers used
    status: str = "coast"  # strong / partial / coast / reacquired
    pos_sd: float = 0.0  # m, the posterior position's largest standard deviation


class BallTracker:
    def __init__(self, markers, sigma=0.0085, q_acc=0.05, q_b=10.0, b_sd0=6.0, bounce_v_sd=(0.4, 0.4, 0.25), bounce_b_sd=6.0,
                 gate_sigma=4.0, gate_min=0.004, geo_min=0.05, sample_sigma=None, reacquire_after=3, reacquire_radius=0.25, h=0.002):
        """markers: BallMarkers (radius, ghost threshold); sigma: m per axis of a sticker marker (2026-11-04, 240 Hz: the lab's ball samples
        scatter ~9 mm per axis; with 3 mm the filter trusted them 3x too much, its gate and ghost test dropped good stickers, and the
        full simulated chain returned 79 % instead of 86 %); q_acc: white acceleration noise on the
        velocity [m^2/s^3]; q_b: random walk of b [m^2/s^5]; b_sd0: b's initial sd [m/s^2] (Magnus of ~150 rad/s at 8 m/s is ~7);
        bounce_v_sd, bounce_b_sd: the bounce model's error (velocity m/s, b m/s^2); gate_sigma, gate_min: the association gate;
        geo_min: the smallest eigenvalue of J^T J a stickers-only fit needs to be a sample; sample_sigma: sd of the shot detector's
        start samples (default 1.5 sigma); h: the prediction's substep."""
        self.bm, self.sigma = markers, float(sigma)
        self.q_acc, self.q_b, self.b_sd0 = q_acc, q_b, b_sd0
        self.bounce_v_sd, self.bounce_b_sd = np.asarray(bounce_v_sd, float), bounce_b_sd
        self.gate_sigma, self.gate_min, self.geo_min = gate_sigma, gate_min, geo_min
        self.sample_sigma = 1.5 * self.sigma if sample_sigma is None else sample_sigma
        self.reacquire_after, self.reacquire_radius, self.h = reacquire_after, reacquire_radius, h
        self.C = flight_constants()
        self.n_status = {}  # frames per status
        self.n_bounces = 0
        self.stop()

    # ---- life -----------------------------------------------------------------------------------------------------------------
    def stop(self):
        self.active, self.x, self.P, self.t, self.misses = False, None, None, None, 0
        self.bounces = []  # capture-clock times of the table bounces this shot's predictions went through

    def start(self, samples):
        """From the shot detector's first samples [(t, pos)]: position and velocity at the last one, fitted with the model's
        acceleration (as the estimator's post-bounce fit); b = 0 with sd b_sd0."""
        ts = np.array([s[0] for s in samples], float)
        X = np.array([s[1] for s in samples], float).reshape(-1, 3)
        if len(ts) < 2 or ts[-1] - ts[0] < 1e-4:
            return
        tc = ts - ts[-1]
        A = np.stack([np.ones_like(tc), tc], 1)
        v = (X[-1] - X[0]) / (ts[-1] - ts[0])
        for _ in range(3):
            acc = self._acc(v, np.zeros(3))
            coef = np.linalg.lstsq(A, X - 0.5 * acc[None] * tc[:, None] ** 2, rcond=None)[0]
            p, v = coef[0], coef[1]
        S = np.linalg.inv(A.T @ A) * self.sample_sigma ** 2
        P = np.zeros((9, 9))
        P[0:3, 0:3], P[0:3, 3:6], P[3:6, 0:3], P[3:6, 3:6] = S[0, 0] * I3, S[0, 1] * I3, S[1, 0] * I3, S[1, 1] * I3
        P[6:9, 6:9] = self.b_sd0 ** 2 * I3
        self.x, self.P, self.t, self.active, self.misses = np.concatenate([p, v, np.zeros(3)]), P, float(ts[-1]), True, 0

    # ---- the model ------------------------------------------------------------------------------------------------------------
    def _acc(self, v, b):
        return -self.C["kd"] * float(np.linalg.norm(v)) * v + b - self.C["g"] * UP

    def _rk2(self, p, v, b, h):
        a0 = self._acc(v, b)
        v1 = v + h * self._acc(v + 0.5 * h * a0, b)
        return p + 0.5 * h * (v + v1), v1

    def _fly(self, p, v, b, dt):
        """dt s of flight; a table bounce applied on the way. Returns p, v, b, and the bounce's time after the start (None: none)."""
        C = self.C
        n = max(1, int(math.ceil(dt / self.h - 1e-9)))
        h = dt / n
        bounced = None
        for i in range(n):
            p1, v1 = self._rk2(p, v, b, h)
            f0, f1 = p[2] - C["r"] - C["top"], p1[2] - C["r"] - C["top"]
            if f0 >= 0.0 > f1:
                tau = f0 / max(f0 - f1, 1e-12)
                pt = p + tau * (p1 - p)
                if abs(pt[0] - C["cx"]) <= C["length"] / 2 and abs(pt[1] - C["cy"]) <= C["width"] / 2:
                    vh = v + tau * (v1 - v)
                    s2 = float(vh @ vh)
                    w = np.cross(vh, b) / (C["km"] * s2) if C["km"] > 0 and s2 > 1e-6 else np.zeros(3)
                    vb, wb = impact(vh, w, UP, C["e"], C["mu"], C["m"], C["r"], C["inertia"])
                    b = C["km"] * np.cross(wb, vb)
                    p1, v1 = self._rk2(pt + 1e-5 * UP, vb, b, (1.0 - tau) * h)
                    bounced = (i + tau) * h
            p, v = p1, v1
        return p, v, b, bounced

    def predict(self, t):
        """The state at capture time t (the filter moves there)."""
        dt = t - self.t
        if dt <= 0:
            return
        x, P = self.x, self.P
        p, v, b = x[0:3], x[3:6], x[6:9]
        s = max(float(np.linalg.norm(v)), 1e-9)
        D = -self.C["kd"] * (s * I3 + np.outer(v, v) / s)  # d(drag acceleration) / dv
        F = np.eye(9)
        F[0:3, 3:6], F[0:3, 6:9] = dt * I3 + 0.5 * dt * dt * D, 0.5 * dt * dt * I3
        F[3:6, 3:6], F[3:6, 6:9] = I3 + dt * D, dt * I3
        qa, qb = self.q_acc, self.q_b
        Q = np.zeros((9, 9))
        Q[0:3, 0:3] = (qa * dt ** 3 / 3 + qb * dt ** 5 / 20) * I3
        Q[0:3, 3:6] = Q[3:6, 0:3] = (qa * dt ** 2 / 2 + qb * dt ** 4 / 8) * I3
        Q[3:6, 3:6] = (qa * dt + qb * dt ** 3 / 3) * I3
        Q[0:3, 6:9] = Q[6:9, 0:3] = qb * dt ** 3 / 6 * I3
        Q[3:6, 6:9] = Q[6:9, 3:6] = qb * dt ** 2 / 2 * I3
        Q[6:9, 6:9] = qb * dt * I3
        p, v, b, bounced = self._fly(p, v, b, dt)
        P = F @ P @ F.T + Q
        if bounced is not None:  # z and its rate turn over (about -e), and the bounce model's error widens velocity and b
            M = np.eye(9)
            M[2, 2] = M[5, 5] = -self.C["e"]
            P = M @ P @ M.T
            P[3:6, 3:6] += np.diag(self.bounce_v_sd ** 2)
            P[6:9, 6:9] += self.bounce_b_sd ** 2 * I3
            self.n_bounces += 1
            self.bounces.append(self.t + bounced)
        self.x, self.P, self.t = np.concatenate([p, v, b]), 0.5 * (P + P.T), t

    # ---- a frame --------------------------------------------------------------------------------------------------------------
    def _gate(self, M):
        """The markers M (n, 3) within the association gate of the predicted centre."""
        if not len(M):
            return M
        c, Ppp = self.x[0:3], self.P[0:3, 0:3]
        d = M - c
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
        u = d / L[:, None]
        S = self.sigma ** 2 + np.einsum("ij,jk,ik->i", u, Ppp, u)
        return M[np.abs(L - self.bm.radius) <= np.maximum(self.gate_sigma * np.sqrt(S), self.gate_min)]

    def _condition(self, c, Sc):
        """The state given the centre's posterior N(c, Sc) (from the prior's position block and the stickers)."""
        P = self.P
        K = P[:, 0:3] @ np.linalg.inv(P[0:3, 0:3])
        self.x = self.x + K @ (c - self.x[0:3])
        P = P - K @ (P[0:3, 0:3] - Sc) @ K.T
        self.P = 0.5 * (P + P.T)

    def _reacquire(self, c):
        self.x = np.concatenate([c, self.x[3:6], self.x[6:9]])
        P = self.P.copy()
        P[0:3, :], P[:, 0:3] = 0.0, 0.0
        P[0:3, 0:3] = (2.0 * self.sigma) ** 2 * I3
        P[3:6, 3:6] += 0.5 ** 2 * I3
        self.P, self.misses = P, 0

    def step(self, t, P_markers, strong=None):
        """One frame of the shot: capture time t, its markers (n, 3) and strong ball candidates (m, 3), table frame -> TrackStep."""
        self.predict(t)
        pred = self.x[0:3].copy()
        M = self._gate(np.asarray(P_markers, float).reshape(-1, 3))
        res = TrackStep(pred=pred)
        if len(M):
            c, Sc, Q = self.bm.fit_prior(M, pred, self.P[0:3, 0:3], self.sigma)
            sample = None
            if len(Q) >= 3:
                cf, lam = self.bm.fit_free(Q, pred)
                if lam >= self.geo_min and np.linalg.norm(cf - Q.mean(0)) <= self.bm.radius:
                    sample = cf
            self._condition(c, Sc)
            self.misses = 0
            res.centre, res.sample, res.k = self.x[0:3].copy(), sample, len(Q)
            res.status = "strong" if sample is not None else "partial"
        else:
            self.misses += 1
            if strong is not None and len(strong) and self.misses >= self.reacquire_after:
                d = np.linalg.norm(np.asarray(strong, float).reshape(-1, 3) - pred, axis=1)
                i = int(np.argmin(d))
                if d[i] <= self.reacquire_radius:
                    self._reacquire(np.asarray(strong, float).reshape(-1, 3)[i])
                    res.centre, res.status = self.x[0:3].copy(), "reacquired"
        res.pos_sd = float(np.sqrt(np.linalg.eigvalsh(self.P[0:3, 0:3])[-1]))
        self.n_status[res.status] = self.n_status.get(res.status, 0) + 1
        return res
