"""OptiTrack as a simulator sees it: the truth (the ball's and the pelvis's table-frame states) turned into the mocap frames the robot
would receive, in a made-up OptiTrack frame the robot does not know (it recovers it from the table markers, TableFrame).

    em = MocapEmulator(origin, R, hz=240, noise=0.001, latency=0.010, pelvis_noise=0.0005, clutter=2, rng=...)
    em.table_markers()                      # the corner markers, OptiTrack coordinates, as recorded once per session
    em.add_ball(t, p_table); em.add_pelvis(t, p_table, R_table)       # truth, as the simulation steps (any rate)
    em.add_torso(t, p_table, R_table)       # (2026-12-11) torso_link's truth: a torso rigid body (its rotation interpolated, not held)
    frames = em.poll(now)                   # MocapFrames whose arrival time (capture + latency) has come, capture time on the sim clock

Frames are taken on a grid of period 1/hz (random phase); a ball marker is present only while `ball_visible`; stray markers
(`clutter`: a stand beyond the far end, a random reflection) make the detector's job honest.

The ball: one marker at its centre (`ball_stickers=0`: a ball covered in reflective material), or a ball with `ball_stickers` dot
stickers spread over it, turning with its spin (add_ball's w; a ball without spin is given a random one of 30-150 rad/s, as a real
ball always turns a little): a sticker is a marker on the surface when at least `min_cams` of the `cameras` (table frame; default 8
round the table, 2.7 m up) face it within `sticker_view_deg`, and `sticker_drop` of those are missed at random.
"""

from __future__ import annotations

import bisect

import numpy as np

from pingpong import config
from pingpong.deploy.mocap import MocapFrame
from pingpong.deploy.table_frame import mat_to_quat_xyzw, quat_xyzw_to_mat  # noqa: F401  (re-exported for callers)


class MocapEmulator:
    def __init__(self, origin, R, hz=240.0, noise=0.001, latency=0.010, pelvis_noise=0.0005, pelvis_rot_noise_deg=0.1, clutter=2,
                 rng=None, marker_height=0.0, ball_stickers=0, cameras=None, sticker_view_deg=65.0, min_cams=2, sticker_drop=0.1,
                 pelvis_pivot=(0.0, 0.0, 0.0), ball_noise=None, far_drop=0.0, far_x=2.2, torso_pivot=(0.0, 0.0, 0.0), torso_body=None):
        self.origin, self.R = np.asarray(origin, float), np.asarray(R, float)  # p_opti = origin + R @ p_table
        self.hz, self.noise, self.latency = hz, noise, latency
        self.pelvis_noise, self.pelvis_rot_noise = pelvis_noise, np.radians(pelvis_rot_noise_deg)
        # the pelvis origin as seen from the rigid body's pivot, in the rigid body's axes (add_pelvis's R; the pelvis's in RoboJuDo's
        # simulation): a Motive pivot that is not at the pelvis origin (run_perception.py --pelvis-pivot undoes it)
        self.pelvis_pivot = np.asarray(pelvis_pivot, float)
        # the torso rigid body (2026-12-11): torso_link's origin seen from its pivot, in the rigid body's axes, and the rigid body's axes
        # in torso_link's (rb = torso_link @ torso_body): what scripts/deploy/torso_calibration.py must find
        self.torso_pivot = np.asarray(torso_pivot, float)
        self.torso_body = np.eye(3) if torso_body is None else np.asarray(torso_body, float)
        self.torso = []  # [(t, p_table, R_table)] torso_link's truth
        # m per axis on the BALL's markers only (None: `noise`): the lab's stickered ball scatters ~6 mm after the sphere fit (5.5 mm per
        # marker), its table markers do not
        self.ball_noise = noise if ball_noise is None else ball_noise
        # each sticker also lost with probability far_drop beyond x = far_x: thin camera coverage over the far half (the lab, 2026-11-02:
        # 17-29 % of frames without a 3-sticker sample there, 2-4 % elsewhere)
        self.far_drop, self.far_x = far_drop, far_x
        self.clutter, self.rng, self.marker_height = clutter, rng or np.random.default_rng(0), marker_height
        self.phase = self.rng.uniform(0, 1.0 / hz)
        self.n_next = 0
        self.ball = []  # [(t, p_table)] truth samples while a shot is on; shots are told apart by gaps between samples
        self._bt = []  # their times
        self.pelvis = []  # [(t, p_table, R_table)]
        self.ball_visible = True
        self.table_pts = None  # the table-corner markers (OptiTrack coordinates) present in every frame
        self.table_rigid_body = False  # True: they come as the table rigid body's (labeled) markers, else as unlabeled ones
        self.seq = 0
        self.static = [np.array([3.4, 1.2, 0.5]), np.array([2.4, -1.3, 0.8])]  # a stand, a reflective cable guard
        T = config.table()["table"]
        xc = T["near_edge_x"] + T["length"] / 2
        a = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        self.cameras = np.asarray(cameras if cameras is not None else np.stack([xc + 3.2 * np.cos(a), 2.6 * np.sin(a), np.full(8, 2.7)], 1), float)
        self.ball_stickers, self.min_cams, self.sticker_drop = int(ball_stickers), min_cams, sticker_drop
        self.cos_view = np.cos(np.radians(sticker_view_deg))
        self.sticker_radius = config.ball()["ball"]["diameter"] / 2.0 + 0.0002
        i = np.arange(max(self.ball_stickers, 1)) + 0.5  # the stickers' directions on the ball, evenly spread (a Fibonacci sphere)
        ph, th = np.arccos(1 - 2 * i / len(i)), np.pi * (1 + 5 ** 0.5) * i
        self.sticker_dirs = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1)
        self.spin = np.zeros(3)
        self._Rb, self._Rb_t = None, None  # the ball's orientation at the last frame it was seen

    def to_opti(self, p):
        return self.origin + self.R @ np.asarray(p, float)

    def table_markers(self):
        """The markers on the table top's corners, OptiTrack coordinates: near-left, near-right, far-left (+ noise)."""
        T = config.table()["table"]
        hw, near, L, h = T["width"] / 2, T["near_edge_x"], T["length"], T["height"] + self.marker_height
        pts = [(near, hw, h), (near, -hw, h), (near + L, hw, h)]
        return [self.to_opti(p) + self.rng.normal(0, self.noise, 3) for p in pts]

    def add_ball(self, t, p, w=None):
        """A truth sample of the ball (table frame); w: its spin [rad/s] (a shot's first sample: its launch spin)."""
        if self.ball_stickers and self._bt and t - self._bt[-1] > 0.02:  # a new shot
            self.spin = np.zeros(3)
        if w is not None:
            self.spin = np.asarray(w, float)
        if self.ball_stickers and np.linalg.norm(self.spin) < 10.0:  # (no draws without stickers: the single-marker stream is unchanged)
            ax = self.rng.normal(size=3)
            self.spin = ax / np.linalg.norm(ax) * self.rng.uniform(30.0, 150.0)
        self.ball.append((t, np.asarray(p, float)))
        self._bt.append(t)

    def _sticker_markers(self, pb, tf):
        """The stickers OptiTrack reconstructs at frame time tf, the ball's centre at pb (table frame)."""
        if self._Rb is None or tf - self._Rb_t > 0.05:  # a new shot: the ball comes in any orientation
            q = self.rng.normal(size=4)
            w_, x, y, z = q / np.linalg.norm(q)
            self._Rb = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w_), 2 * (x * z + y * w_)],
                                 [2 * (x * y + z * w_), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w_)],
                                 [2 * (x * z - y * w_), 2 * (y * z + x * w_), 1 - 2 * (x * x + y * y)]])
        else:  # turned by the spin since the last frame (Rodrigues)
            th = self.spin * (tf - self._Rb_t)
            a = np.linalg.norm(th)
            if a > 1e-12:
                k = th / a
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                self._Rb = (np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K) @ self._Rb
        self._Rb_t = tf
        n = self.sticker_dirs @ self._Rb.T
        p = pb + self.sticker_radius * n
        d = self.cameras[None] - p[:, None]
        d /= np.linalg.norm(d, axis=2, keepdims=True)
        ok = (np.einsum("ij,ikj->ik", n, d) > self.cos_view).sum(1) >= self.min_cams
        ok &= self.rng.random(len(p)) >= self.sticker_drop + (self.far_drop if pb[0] > self.far_x else 0.0)
        return p[ok]

    def add_pelvis(self, t, p, R):
        self.pelvis.append((t, np.asarray(p, float), np.asarray(R, float)))

    def add_torso(self, t, p, R):
        self.torso.append((t, np.asarray(p, float), np.asarray(R, float)))

    def _torso_at(self, tf):
        """torso_link at tf: position and rotation interpolated (the waist turns fast: the pelvis's held rotation would be ms off)."""
        tl = self.torso
        if not tl:
            return None
        if tf <= tl[0][0]:
            return tl[0][1], tl[0][2]
        if tf >= tl[-1][0]:
            return tl[-1][1], tl[-1][2]
        k = next(i for i in range(len(tl) - 1, 0, -1) if tl[i - 1][0] <= tf)
        (t0, p0, R0), (t1, p1, R1) = tl[k - 1], tl[k]
        a = (tf - t0) / max(t1 - t0, 1e-9)
        D = R0.T @ R1  # R0 -> R1, turned by a part a of its angle
        ang = np.arccos(np.clip((np.trace(D) - 1.0) / 2.0, -1.0, 1.0))
        if ang < 1e-9:
            return p0 + a * (p1 - p0), R0
        ax = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]) / (2.0 * np.sin(ang))
        K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
        return p0 + a * (p1 - p0), R0 @ (np.eye(3) + np.sin(a * ang) * K + (1 - np.cos(a * ang)) * K @ K)

    def _ball_at(self, tf, max_gap=0.02):
        """The ball's truth position at tf, interpolated between the two samples around it; None when tf is outside the samples
        or between two shots (samples more than max_gap apart are not joined)."""
        b = self.ball
        if len(b) < 2 or tf < b[0][0] or tf > b[-1][0]:
            return None
        i = bisect.bisect_right(self._bt, tf) - 1
        i = min(max(i, 0), len(b) - 2)
        (t0, p0), (t1, p1) = b[i], b[i + 1]
        return None if t1 - t0 > max_gap else p0 + (tf - t0) / max(t1 - t0, 1e-9) * (p1 - p0)

    def _pelvis_at(self, tf):
        pl = self.pelvis
        if not pl:
            return None
        if tf <= pl[0][0]:
            return pl[0][1], pl[0][2]
        for k in range(len(pl) - 1, 0, -1):
            if pl[k - 1][0] <= tf:
                (t0, p0, R0), (t1, p1, R1) = pl[k - 1], pl[min(k, len(pl) - 1)]
                a = np.clip((tf - t0) / max(t1 - t0, 1e-9), 0, 1)
                return p0 + a * (p1 - p0), (R0 if a < 0.5 else R1)
        return pl[-1][1], pl[-1][2]

    def poll(self, now, hide_ball=False):
        """The frames whose capture grid time tf has arrived by `now` (tf + latency <= now). hide_ball: the ball is not seen
        (after our paddle has it, the opponent's side is empty, ...)."""
        out, dt = [], 1.0 / self.hz
        while self.phase + self.n_next * dt + self.latency <= now + 1e-12:
            tf = self.phase + self.n_next * dt
            self.n_next += 1
            markers = []
            pb = None if hide_ball else self._ball_at(tf)
            if pb is not None and self.ball_stickers:
                markers += [self.to_opti(q) + self.rng.normal(0, self.ball_noise, 3) for q in self._sticker_markers(pb, tf)]
            elif pb is not None:
                markers.append(self.to_opti(pb) + self.rng.normal(0, self.ball_noise, 3))
            markers += [self.to_opti(s) + self.rng.normal(0, self.noise, 3) for s in self.static]
            table = None
            if self.table_pts is not None:
                tp = [q + self.rng.normal(0, self.noise, 3) for q in self.table_pts]
                if self.table_rigid_body:
                    table = np.array(tp)
                else:
                    markers += tp
            for _ in range(self.rng.integers(0, self.clutter + 1)):
                markers.append(self.to_opti(self.rng.uniform([-0.5, -1.5, 0.2], [4.0, 1.5, 2.0])))
            pel = self._pelvis_at(tf)
            pos = quat = None
            if pel is not None:
                p, Rp = pel
                w = self.rng.normal(0, self.pelvis_rot_noise, 3)
                K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
                Rw = self.R @ (np.eye(3) + K) @ Rp
                pos, quat = self.to_opti(p - Rp @ self.pelvis_pivot) + self.rng.normal(0, self.pelvis_noise, 3), mat_to_quat_xyzw(Rw)
            tor = self._torso_at(tf)
            tpos = tquat = None
            if tor is not None:  # the rigid body: torso_link turned by torso_body, its pivot torso_pivot (rb axes) from torso_link's origin
                p, Rt = tor
                Rb = Rt @ self.torso_body
                w = self.rng.normal(0, self.pelvis_rot_noise, 3)
                K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
                tpos = self.to_opti(p - Rb @ self.torso_pivot) + self.rng.normal(0, self.pelvis_noise, 3)
                tquat = mat_to_quat_xyzw(self.R @ (np.eye(3) + K) @ Rb)
            self.seq += 1
            out.append(MocapFrame(t=tf, pelvis_pos=pos, pelvis_quat=quat, markers=np.array(markers).reshape(-1, 3), seq=self.seq,
                                  t_arrival=tf + self.latency, table_markers=table, torso_pos=tpos, torso_quat=tquat))
        # keep the histories short
        if len(self.pelvis) > 40:
            self.pelvis = self.pelvis[-20:]
        if len(self.torso) > 200:
            self.torso = self.torso[-100:]
        if len(self.ball) > 600:
            self.ball, self._bt = self.ball[-300:], self._bt[-300:]
        return out
