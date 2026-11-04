"""Which unlabeled markers are one ball, and where its centre is (table frame, z up).

Two kinds of ball, no setting needed:
    covered     a ball covered in reflective material is one marker, at its centre (Motive reports a reflective sphere's centre,
                as for any marker)
    stickers    a ball with dot stickers gives one marker per sticker OptiTrack sees (often 2-5), each on the surface, a radius from
                the centre. The cameras see the stickers that face them, so the markers' mean sits several mm toward the cameras
                (above the centre, the cameras being mounted high) and jumps as the ball spins.

    group   markers within one ball diameter (+ `margin`) of a first one are one ball; markers closer than `merge` to each other are
            one marker seen twice
    centre  1 marker: itself (a covered ball's centre)
            3+ markers: the centre of the sphere of the ball's radius through them (least squares), started below their mean (the
                cameras look down), so that with 3 markers the right one of the two mirror solutions comes out; a marker far off the
                sphere (a ghost) is dropped first
            2 markers: the same fit; the circle of solutions is narrowed to its point nearest the start (a weak estimate)
    keep    groups of at least `min_markers` (KINDS: covered 1, stickers 3). For a stickered ball, 1 or 2 markers are a sticker or two,
            8-20 mm off the centre, and the ball estimator does not reject them (simulation: its gate dropped 0.0 % of samples); with
            them the robot returned 2 points fewer balls and some shots started up to 30 ms late, without them as many as with a
            covered ball. They are about 6 % of the frames when OptiTrack sees 2-5 stickers.
In simulation (8 cameras round the table, 6 stickers, 1 mm noise per marker) the fit from 4+ markers is within 1.4 mm of the centre
(p50; 3 markers 2 mm), where the markers' mean sits 6 mm high (tests/deploy/test_ball_markers.py).
"""

from __future__ import annotations

import numpy as np

KINDS = {"covered": 1, "stickers": 3}  # the kind of ball -> min_markers
DETECTOR = {"covered": {"line_tol": 0.006, "pending_miss": 1},  # the shot detector's settings for the kind of ball:
            "stickers": {"line_tol": 0.010, "pending_miss": 4}}
# stickers: the straight-line check looser (a centre from 3 stickers can be 4-5 mm off, and single markers - what the check guards
# against: a stray one jumping onto a static one - are no candidates then), and a path not dropped when a few frames in a row show
# fewer than 3 stickers


class BallMarkers:
    def __init__(self, min_markers=1, radius=None, margin=0.006, merge=0.004, below=0.3, outlier=0.003, up=(0.0, 0.0, 1.0)):
        """min_markers: a group with fewer is no ball sample (an int, or a kind of KINDS); radius: the ball's radius to the stickers'
        faces [m] (default: ball.yaml's diameter / 2 + 0.2 mm of sticker); below: where the fit starts, in radii below the markers'
        mean; outlier: a marker this far off the fitted sphere is dropped (4+ markers)."""
        self.min_markers = KINDS[min_markers] if isinstance(min_markers, str) else int(min_markers)
        if radius is None:
            from pingpong import config

            radius = config.ball()["ball"]["diameter"] / 2.0 + 0.0002
        self.radius, self.margin, self.merge, self.below, self.outlier = float(radius), margin, merge, below, outlier
        self.up = np.asarray(up, float) / np.linalg.norm(up)

    def groups(self, P):
        """Index arrays, one per ball-sized group of markers P (n, 3)."""
        left, out, reach = list(range(len(P))), [], 2.0 * self.radius + self.margin
        while left:
            d = np.linalg.norm(P[left] - P[left[0]], axis=1)
            near = [left[j] for j in np.where(d <= reach)[0]]
            out.append(np.array(near))
            taken = set(near)
            left = [i for i in left if i not in taken]
        return out

    def _dedupe(self, Q):
        """Markers closer than `merge` to each other -> their mean (one sticker reconstructed twice, a covered ball split)."""
        out, left = [], list(range(len(Q)))
        while left:
            d = np.linalg.norm(Q[left] - Q[left[0]], axis=1)
            near = [left[j] for j in np.where(d <= self.merge)[0]]
            out.append(Q[near].mean(0))
            taken = set(near)
            left = [i for i in left if i not in taken]
        return np.array(out)

    def _fit(self, Q, iters=8, start=None, w=0.01):
        rho = self.radius
        c0 = Q.mean(0) - self.below * rho * self.up if start is None else np.asarray(start, float)
        c = c0.copy()  # the prior w (about 1 cm): it fixes the directions the markers leave open (2 markers; 3 near a great circle)
        # and barely moves the others
        for _ in range(iters):
            d = c - Q
            L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            J = d / L[:, None]
            g = J.T @ (L - rho) + w * (c - c0)
            c = c - np.linalg.solve(J.T @ J + w * np.eye(3), g)
        return c, np.abs(np.linalg.norm(c - Q, axis=1) - rho)

    def centre(self, Q):
        """(centre, number of markers used) of one group Q (k, 3)."""
        Q = self._dedupe(np.asarray(Q, float).reshape(-1, 3))
        if len(Q) == 1:
            return Q[0], 1
        c, r = self._fit(Q)
        while len(Q) > 3 and r.max() > self.outlier:  # a ghost: drop the marker farthest off the sphere, fit again
            Q = np.delete(Q, int(np.argmax(r)), axis=0)
            c, r = self._fit(Q)
        if np.linalg.norm(c - Q.mean(0)) > self.radius:  # not a ball's markers after all (a stray marker in the group): their mean
            return Q.mean(0), len(Q)
        return c, len(Q)

    # ---- with a predicted centre (ball_tracker.py) --------------------------------------------------------------------------------
    def fit_prior(self, Q, c_pred, P_pred, sigma, iters=6):
        """The centre of markers Q (k, 3) given a predicted centre N(c_pred, P_pred): the minimum of
            sum_i (|m_i - c| - r)^2 / sigma^2 + (c - c_pred)^T P_pred^-1 (c - c_pred)
        (Gauss-Newton from c_pred). One or two markers then fix the directions they can and the prediction the rest. A marker farther
        off the sphere than max(outlier, 3 sigma) is a ghost: the worst is dropped and the fit repeated. Returns (centre, its
        covariance, the markers kept)."""
        Q = self._dedupe(np.asarray(Q, float).reshape(-1, 3))
        c_pred = np.asarray(c_pred, float)
        Ai, wq = np.linalg.inv(P_pred), 1.0 / sigma ** 2
        thr = max(self.outlier, 3.0 * sigma)
        while True:
            c = c_pred.copy()
            for _ in range(iters):
                d = c - Q
                L = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
                J = d / L[:, None]
                H = wq * J.T @ J + Ai
                c = c - np.linalg.solve(H, wq * J.T @ (L - self.radius) + Ai @ (c - c_pred))
            res = np.abs(np.linalg.norm(c - Q, axis=1) - self.radius)
            if len(Q) > 1 and res.max() > thr:
                Q = np.delete(Q, int(np.argmax(res)), axis=0)
                continue
            d = c - Q
            J = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
            return c, np.linalg.inv(wq * J.T @ J + Ai), Q

    def fit_free(self, Q, start):
        """The stickers-only centre of 3+ markers (no prior worth the name: an independent measurement), started at `start` so that
        the right one of 3 markers' two mirror solutions comes out, and the smallest eigenvalue of J^T J there (the geometry: small
        when the markers lie near one great circle, and the centre is loose across it)."""
        c, _ = self._fit(np.asarray(Q, float).reshape(-1, 3), start=start, w=1e-4)
        d = c - Q
        J = d / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
        return c, float(np.linalg.eigvalsh(J.T @ J)[0])

    def candidates(self, P, min_markers=None):
        """Unlabeled markers P (n, 3), table frame -> ball candidates C (m, 3) and how many markers made each (m,). min_markers:
        this call's minimum instead of the kind's (1: every group, for tracking only)."""
        P = np.asarray(P, float).reshape(-1, 3)
        if len(P) == 0:
            return P, np.zeros(0, int)
        lo = self.min_markers if min_markers is None else int(min_markers)
        cs = [x for x in (self.centre(P[g]) for g in self.groups(P)) if x[1] >= lo]
        return np.array([c for c, _ in cs]).reshape(-1, 3), np.array([k for _, k in cs], int)
