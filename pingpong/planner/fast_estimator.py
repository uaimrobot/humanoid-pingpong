"""The ball estimator of pingpong/planner/ball_estimator.py ("spin" mode) for ONE ball, online: observations arrive one by one,
an estimate is asked for at any time, and the bounce on our half is found from the data (the batch estimator is told it).

Before the bounce: position, velocity and spin at the first observation fitted to every observation so far by integrating the
flight model (Gauss-Newton, finite-difference Jacobian, a zero-mean spin prior of width spin_sigma across the flight direction
and spin_sigma_par along it; a spin smaller than spin_deadband or than spin_significance of its own standard deviations counts
as 0). After the bounce (once min_post observations of it exist): position and velocity fitted to the most recent <= fit_max s
with the spin the bounce model gives the last pre-bounce estimate (simulated through the table contact from backoff s before
the bounce). As the batch estimator, in float64 (it fits in float64 but simulates the flight in float32).

The bounce time: the moment the latest pre-bounce fit reaches the table top. Once an estimate is asked for after that moment it
is frozen (refined once with the observations up to it), and later observations count as after the bounce.

Real cameras (2026-10-26): observations sit on the camera grid (t = first + k / cam_hz) but frames may be missing; each one is
fitted at its own grid step. Outliers: after a fit, the observation farthest from it is dropped if farther than
max(gate_sigma * noise, gate_min) and the fit repeated (the worst first: one far point bends the fit for all the others; at
most gate_max_drop, and only while > gate_min_obs remain). When the latest >= 3 observations in a row are dropped or still off
the fit and no bounce is known yet, the ball has bounced in between (the case where the pre-bounce fits'
table contact fell outside the table): the bounce is set there. Without missing frames, outliers and such a missed bounce,
all of this gives exactly the fits above.

A bounce on the FAR half (far_restart, 2026-12-22, off by default): a ball thrown to bounce on the thrower's half first (as a
serve) touches the table twice. Only one bounce is tracked, and the far one would be counted as ours: the real bounce on our half
then makes two and the planner finds no valid crossing anywhere (2026-12-22 robot runs: such balls planned 4 of 12, balls bouncing
on our half only 58 of 60). With far_restart, a bounce found beyond the net starts the ball afresh: the observations up to it are
dropped and the flight after it is fitted as a new incoming ball, whose bounce on our half is then the one found and counted.
"""

from __future__ import annotations

import bisect
import math

import numpy as np
from numba import njit

from pingpong.planner.fast_planner import _impact, _km_post, _rk2


@njit(cache=True, nogil=True)
def fly_grid(th, K, dt, kd, km, g):
    """Free flights from the states th (B, 9) = position, velocity, spin, sampled at 0, dt, ..., K dt: positions (B, K+1, 3)
    and velocities. RK2 with <= 5 ms substeps (BallEstimator._fly_grid)."""
    B = th.shape[0]
    sub = max(1, int(math.ceil(dt / 0.005 - 1e-9)))
    h = dt / sub
    P = np.empty((B, K + 1, 3))
    V = np.empty((B, K + 1, 3))
    for b in range(B):
        p, v, w = th[b, 0:3].copy(), th[b, 3:6].copy(), th[b, 6:9].copy()
        P[b, 0], V[b, 0] = p, v
        for k in range(K):
            for _ in range(sub):
                p, v = _rk2(p, v, w, h, kd, km, g)
            P[b, k + 1], V[b, k + 1] = p, v
    return P, V


@njit(cache=True, nogil=True)
def through_bounce(p, v, w, h, horizon, C):
    """BallSim from (p, v, w) until it bounces on our half of the table: the state right after that step and the time (inf:
    no bounce within the horizon)."""
    kd, km, g, r, m, inertia = C[0], C[1], C[2], C[3], C[4], C[5]
    cx, cy, th, tl, tw, te, tmu = C[6], C[7], C[8], C[9], C[10], C[11], C[12]
    up = np.array([0.0, 0.0, 1.0])
    for i in range(int(horizon / h)):
        p1, v1 = _rk2(p, v, w, h, kd, km, g)
        f0, f1 = p[2] - r - th, p1[2] - r - th
        if f0 >= 0 and f1 < 0:
            tau = f0 / max(f0 - f1, 1e-12)
            pt = p + min(max(tau, 0.0), 1.0) * (p1 - p)
            if abs(pt[0] - cx) <= tl / 2 and abs(pt[1] - cy) <= tw / 2:
                vh = v + tau * (v1 - v)
                vb, wb = _impact(vh, w, up, te, tmu, m, r, inertia)
                ph = p + tau * (p1 - p) + 1e-5 * up
                if ph[0] < cx:
                    pn, vn = _rk2(ph, vb, wb, (1.0 - tau) * h, kd, _km_post(C), g)
                    return pn, vn, wb, (i + 1) * h
                return p1, v1, np.zeros(3), np.inf
        p, v = p1, v1
    return p, v, np.zeros(3), np.inf  # (the batch estimator's state is zero without a bounce)


@njit(cache=True, nogil=True)
def table_contact_time(p, v, w, h, horizon, C):
    """When the free flight from (p, v, w) reaches the table top inside the table (inf: not within the horizon)."""
    kd, km, g, r = C[0], C[1], C[2], C[3]
    cx, cy, th, tl, tw = C[6], C[7], C[8], C[9], C[10]
    for i in range(int(horizon / h)):
        p1, v1 = _rk2(p, v, w, h, kd, km, g)
        f0, f1 = p[2] - r - th, p1[2] - r - th
        if f0 >= 0 and f1 < 0:
            tau = f0 / max(f0 - f1, 1e-12)
            pt = p + tau * (p1 - p)
            if abs(pt[0] - cx) <= tl / 2 and abs(pt[1] - cy) <= tw / 2:
                return (i + tau) * h
        p, v = p1, v1
    return np.inf


class OnlineEstimator:
    """One incoming ball: `add(t, pos)` per observation (camera time, measured position), `estimate(t_av)` = (p, v, w, t_ref,
    bounces before t_ref) from the observations up to t_av."""

    def __init__(self, C, cam_hz, noise, fit_max=0.2, min_post=4, spin_sigma=40.0, spin_sigma_par=15.0, spin_deadband=15.0,
                 spin_significance=2.5, bounce_backoff=0.03, sim_dt=0.002, known_bounce=None, gate_sigma=8.0, gate_min=0.03,
                 gate_min_obs=6, gate_max_drop=5, spin_prior=0.0, far_restart=False):
        """spin_prior [rad/s] (2026-12-06, 0 = off = the zero-mean prior): the pre-bounce spin prior's mean is this much TOPSPIN
        (axis z x the horizontal flight direction) instead of none; the deadband / significance tests then measure the spin's
        departure from it and fall back to it, not to 0. Robot returns carry ~ +45 rad/s of topspin; with the zero-mean prior an
        early fit (0.1 s of flight) drops it and plans a short ball too deep.
        far_restart (2026-12-22, off = as before): a bounce found on the far half (the observation nearest it beyond the net, x > the
        table centre C[6]) starts the ball afresh once min_post observations after it are there (until then: the flight before it, 0
        bounces); far_bounces lists the times it restarted at (see the module docstring)."""
        self.spin_prior = float(spin_prior)
        self.far_restart = bool(far_restart)
        self.far_bounces = []  # far_restart: the far-half bounce times the ball was started afresh at
        self.C, self.cam_hz, self.dt, self.noise = np.asarray(C, float), cam_hz, 1.0 / cam_hz, noise
        self.kd, self.km, self.g = self.C[0], self.C[1], self.C[2]
        self.km_post = float(_km_post(self.C))  # the spin's effect after the bounce on our half (FastPlanner fitted_bounce)
        self.fit_max, self.min_post = fit_max, min_post
        self.spin_sigma, self.spin_sigma_par = spin_sigma, spin_sigma_par
        self.deadband, self.significance, self.backoff, self.h = spin_deadband, spin_significance, bounce_backoff, sim_dt
        self.known_bounce = known_bounce  # a bounce time given from outside (as the batch estimator), else found from the data
        self.gate = max(gate_sigma * noise, gate_min) if gate_sigma > 0 else np.inf  # m: an observation this far from the fit is an outlier
        self.gate_min_obs, self.gate_max_drop = gate_min_obs, gate_max_drop
        self.n_gated = 0  # observations dropped as outliers by the latest fit
        self._tail_break = None  # (last kept, first dropped) observation times when the gate cut off the latest ones
        self.t, self.obs = [], []
        self.tb = np.inf if known_bounce is None else known_bounce
        self._bounce = None
        self._last_pre = None  # (fit at t_ref, its predicted table contact time)

    def add(self, t, pos):
        t = float(t)
        if not self.t or t >= self.t[-1]:
            self.t.append(t)
            self.obs.append(np.asarray(pos, float))
        else:  # 2026-12-22: a frame that arrived after a later one (Motive sends a few out of order): put in its place, as the fits need
            i = bisect.bisect_right(self.t, t)  # (out of order, a fit's last observation could lie before an earlier one's grid step)
            self.t.insert(i, t)
            self.obs.insert(i, np.asarray(pos, float))

    # ---- fits
    def _fit_spin_pre(self, seg1, iters=5):
        """BallEstimator._fit_spin_pre for the observations at times <= seg1 (relative to the first): p, v, w at the last one
        used, and its time. The state is fitted at the first observation's grid step."""
        t0 = self.t[0]
        kg = np.rint((np.asarray(self.t) - t0) * self.cam_hz).astype(np.int64)  # grid steps from the first observation
        k_cap = int(max(math.floor((seg1 - t0) * self.cam_hz + 1e-6), 1))
        used = [i for i in range(len(self.t)) if kg[i] <= k_cap]
        ks, obs = kg[used], np.array([self.obs[i] for i in used])
        orig = np.arange(len(used))
        x = self._fit_pre_core(ks, obs, iters)
        self.n_gated, self._tail_break = 0, None
        if len(ks) >= self.gate_min_obs:
            dropped = np.zeros(len(used), bool)
            r = self._resid_pre(x, ks, obs)
            for _ in range(self.gate_max_drop):  # outliers, the worst first (one far point bends the fit for all the others)
                i = int(np.argmax(r))
                if r[i] <= self.gate or len(ks) <= self.gate_min_obs:
                    break
                dropped[orig[i]] = True
                keep = np.arange(len(ks)) != i
                ks, obs, orig = ks[keep], obs[keep], orig[keep]
                x = self._fit_pre_core(ks, obs, iters)
                r = self._resid_pre(x, ks, obs)
                self.n_gated += 1
            off = dropped.copy()
            off[orig] = r > self.gate
            tail = 0
            while tail < len(off) and off[len(off) - 1 - tail]:
                tail += 1
            if 3 <= tail < len(off):  # the latest observations all leave the arc: the ball bounced (or was hit) in between
                j = len(off) - 1 - tail
                self._tail_break = (self.t[used[j]], self.t[used[j + 1]])
        K = int(kg[used[-1]])
        P, V = fly_grid(x[None], K, self.dt, self.kd, self.km, self.g)
        return P[0, K], V[0, K], x[6:].copy(), self.t[used[-1]]

    def _resid_pre(self, x, ks, obs):
        P, _ = fly_grid(x[None], int(ks[-1]), self.dt, self.kd, self.km, self.g)
        return np.sqrt(((obs - P[0][ks]) ** 2).sum(-1))

    def _fit_pre_core(self, ks, obs, iters):
        """The Gauss-Newton fit of the state at grid step 0 to the observations obs at grid steps ks: x = (p, v, w)."""
        K = int(ks[-1])
        k0 = int(ks[0])
        jj = min(int(np.searchsorted(ks, k0 + min(K - k0, 5))), len(ks) - 1)  # the observation ~5 steps after the first one
        kk = int(ks[jj]) - k0
        v_guess = (obs[jj] - obs[0]) * self.cam_hz / kk
        # the prior's spin (scaled by 1/100 as the state): 0, or spin_prior of topspin about z x the horizontal flight direction
        hz = np.array([-v_guess[1], v_guess[0], 0.0])
        wp = hz / max(np.linalg.norm(hz), 1e-9) * (self.spin_prior / 100.0) if self.spin_prior else np.zeros(3)
        th = np.concatenate([obs[0] - v_guess * k0 / self.cam_hz, v_guess, wp])
        scale = np.array([1.0] * 6 + [100.0] * 3)
        eps = np.array([1e-3] * 3 + [1e-2] * 3 + [5e-2] * 3)
        l_perp, l_par = (self.noise / (self.spin_sigma / 100.0)) ** 2, (self.noise / (self.spin_sigma_par / 100.0)) ** 2
        E = np.eye(9)

        def jac(th_, n_par):
            B = np.vstack([th_[None]] + [th_[None] + eps[k] * E[k][None] for k in range(n_par)]) * scale
            P_, _ = fly_grid(B, K, self.dt, self.kd, self.km, self.g)
            f0 = P_[0][ks]
            J = np.stack([((P_[1 + k][ks] - f0) / eps[k]).reshape(-1) for k in range(n_par)], -1)
            return f0, J

        H = None
        for _ in range(iters):
            f0, J = jac(th, 9)
            r = (obs - f0).reshape(-1)
            vh = th[3:6] / max(np.linalg.norm(th[3:6]), 1e-9)
            L = np.zeros((9, 9))
            L[6:, 6:] = l_perp * np.eye(3) + (l_par - l_perp) * np.outer(vh, vh)
            H = J.T @ J + L
            th = th + np.linalg.solve(H, J.T @ r - L @ (th - np.concatenate([np.zeros(6), wp])))
            dw = th[6:] - wp
            wn = max(np.linalg.norm(dw), 1e-9)
            th = np.concatenate([th[:6], wp + dw * min(3.0 * self.spin_sigma / 100.0 / wn, 1.0)])
        x = th * scale
        if self.deadband > 0 or self.significance > 0:  # small = noise: refit position, velocity with the spin at 0
            Cw = np.linalg.inv(H)[6:, 6:]
            var_perp = np.trace(Cw) - vh @ Cw @ vh
            sd_w = 100.0 * self.noise * math.sqrt(max(var_perp, 0.0))
            dwx = x[6:] - 100.0 * wp  # the spin's departure from the prior's (= the spin itself with the zero-mean prior)
            w_perp = dwx - (dwx @ vh) * vh
            if np.linalg.norm(dwx) < self.deadband or np.linalg.norm(w_perp) < self.significance * sd_w:
                th0 = th.copy()
                th0[6:] = wp
                for _ in range(2):
                    f0, J = jac(th0, 6)
                    r = (obs - f0).reshape(-1)
                    th0[:6] = th0[:6] + np.linalg.solve(J.T @ J, J.T @ r)
                th, x = th0, th0 * scale
        return x

    def _fit_post(self, w):
        """BallEstimator._fit (ballistic, the acceleration of the flight model at the fitted velocity) over the observations of
        the post-bounce segment within fit_max of the latest one used."""
        idx = self._post_idx
        t_ref = self.t[idx[-1]]
        tc = np.array([self.t[i] for i in idx]) - t_ref
        obs = np.array([self.obs[i] for i in idx])
        c, acc = self._fit_post_core(tc, obs, w)
        for _ in range(self.gate_max_drop):  # outliers, the worst first, as before the bounce
            if len(tc) <= self.gate_min_obs:
                break
            r = np.sqrt(((obs - (c[0][None] + c[1][None] * tc[:, None] + 0.5 * acc[None] * tc[:, None] ** 2)) ** 2).sum(-1))
            i = int(np.argmax(r))
            if r[i] <= self.gate:
                break
            keep = np.arange(len(tc)) != i
            tc, obs = tc[keep], obs[keep]
            c, acc = self._fit_post_core(tc, obs, w)
            self.n_gated += 1
        return c[0], c[1], t_ref

    def _fit_post_core(self, tc, obs, w):
        A = np.stack([np.ones_like(tc), tc], -1)
        AtA = A.T @ A + 1e-9 * np.eye(2)
        v = np.zeros(3)
        for _ in range(3):
            s = np.linalg.norm(v)
            acc = np.array([0.0, 0.0, -self.g]) - self.kd * s * v + self.km_post * np.cross(w, v)
            y = obs - 0.5 * acc[None] * tc[:, None] ** 2
            c = np.linalg.solve(AtA, A.T @ y)
            v = c[1]
        return c, acc

    def bounce_state(self):
        """The state right after the bounce, from the last pre-bounce estimate (all observations up to the bounce)."""
        if self._bounce is None:
            pe, ve, we, t_ref = self._fit_spin_pre(self.tb)
            d = self.backoff
            if d > 0:
                s = np.linalg.norm(ve)
                acc = np.array([0.0, 0.0, -self.g]) - self.kd * s * ve + self.km * np.cross(we, ve)
                pe, ve, t_ref = pe - ve * d + 0.5 * acc * d * d, ve - acc * d, t_ref - d
            p_b, v_b, w_b, tau = through_bounce(pe, ve, we, self.h, 0.6, self.C)
            self._bounce = dict(p=p_b, v=v_b, w=w_b, t=t_ref + tau, got=bool(np.isfinite(tau)))
        return self._bounce

    # ---- a bounce on the far half (far_restart)
    def _on_far_half(self, tb):
        """The bounce at tb was beyond the net: the observation nearest it in time is on the far half."""
        i = int(np.argmin(np.abs(np.asarray(self.t) - tb)))
        return bool(self.obs[i][0] > self.C[6])

    def _restart(self, tb):
        """The ball afresh from the far bounce at tb: only the observations after it, no bounce known."""
        keep = [i for i in range(len(self.t)) if self.t[i] > tb + 1e-9]
        self.t, self.obs = [self.t[i] for i in keep], [self.obs[i] for i in keep]
        self.far_bounces.append(float(tb))
        self.tb, self._bounce, self._last_pre, self._tail_break = np.inf, None, None, None

    # ---- the estimate
    def _contact_after(self, p, v, w, t_ref):
        return t_ref + table_contact_time(p, v, w, self.h, 1.0, self.C)

    def estimate(self, t_av):
        """(p, v, w, t_ref, prior bounces) from the observations at times <= t_av."""
        if self.known_bounce is None and not np.isfinite(self.tb) and self._last_pre is not None and t_av >= self._last_pre[1]:
            tb = self._last_pre[1]  # the last pre-bounce fit's table contact has passed: the bounce, refined once
            p, v, w, t_ref = self._fit_spin_pre(tb)
            tb2 = self._contact_after(p, v, w, t_ref)
            self.tb = tb2 if np.isfinite(tb2) and abs(tb2 - tb) < 0.02 else tb
        if self.far_restart and self.known_bounce is None and np.isfinite(self.tb) and self._on_far_half(self.tb):
            if sum(1 for t in self.t if self.tb + 1e-9 < t <= t_av + 1e-9) < self.min_post:
                p, v, w, t_ref = self._fit_spin_pre(min(self.tb, t_av))  # too few after it yet: the flight before it
                return p, v, w, t_ref, 0
            self._restart(self.tb)
            return self.estimate(t_av)
        n_av = sum(1 for t in self.t if t <= t_av + 1e-9)
        post = np.isfinite(self.tb) and t_av >= self.tb + self.min_post / self.cam_hz
        if not post:
            p, v, w, t_ref = self._fit_spin_pre(min(self.tb, t_av))
            if not np.isfinite(self.tb) and self.known_bounce is None and self._tail_break is not None:
                self.tb = 0.5 * (self._tail_break[0] + self._tail_break[1])  # a bounce the pre-bounce fits did not foresee
                return self.estimate(t_av)
            if not np.isfinite(self.tb):
                self._last_pre = ((p, v, w, t_ref), self._contact_after(p, v, w, t_ref))
            return p, v, w, t_ref, 0
        lo = max(self.tb, t_av - self.fit_max)
        self._post_idx = [i for i in range(n_av) if self.t[i] > lo + 1e-9 and self.t[i] <= t_av + 1e-9]
        b = self.bounce_state()
        if len(self._post_idx) < 3:  # frames missing right after the bounce: the bounce model's state until there are enough
            return b["p"].copy(), b["v"].copy(), b["w"].copy(), b["t"], 1
        p, v, t_ref = self._fit_post(b["w"])
        return p, v, b["w"].copy(), t_ref, 1
