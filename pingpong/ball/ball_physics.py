"""Analytic table tennis ball for RL training: batched torch, any device, no physics-engine contact.

Why: Isaac Lab runs PhysX on the GPU without CCD, so a 40 mm ball tunnels through a 7 mm blade at
rally speeds (scripts/checks/verify_ball.py). Here the ball is integrated analytically and
every collision is found by a swept test along the ball's path relative to the moving geometry,
so nothing is missed at any speed. Every physical constant is an explicit, per-env parameter that
can be calibrated against the real ball and randomized for sim2real.

Model
  flight   dv/dt = -k_d |v| v + k_m (w x v) + g          (the standard drag + Magnus model,
           e.g. Achterhold et al. 2023, arXiv 2305.15189, Eq. 1); spin constant in flight
  impacts  rigid hollow ball (I = 2/3 m r^2) on a surface moving with velocity v_s:
           normal impulse  Jn = -(1+e) m (v - v_s).n
           tangential: the contact point slides with friction mu*Jn, or grips (rolls) once the
           slip is stopped, whichever needs the smaller impulse (Nakashima et al. 2010)
  geometry everything the ball can touch, each found by a swept test:
           paddle face   elliptical blade (CAD: 159 x 150 mm, 7 mm) at `right_paddle_face`
           paddle rim    a ring of capsules round the blade edge (radius = half the thickness)
           robot body    one or more capsules per link, fitted to the URDF collision meshes
                         (assets/capsules.json), moving with the link poses
           table top     ITTF 2.74 x 1.525 m at 0.76 m; e 0.93, mu 0.25 (Nakashima et al. 2010)
           net           soft mesh panel (absorbs), top cord and two posts (capsules)
           floor
  The paddle, rim, net and body coefficients are ESTIMATES until measured.

Usage, every env physics step (dt):
    face0, body0 = poses before sim.step()      # face: (pos (N,3), quat wxyz (N,4));
    sim.step(); robot.update(dt)                # bodies: (pos (N,B,3), quat wxyz (N,B,4)), world
    face1, body1 = poses after
    ev = ball.step(dt, face0, face1, body0, body1)
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch

from pingpong import config

# ----------------------------------------------------------------------------- parameters
# Every default below comes from configs/hardware/{ball,table,robot_parts}.yaml: edit the YAML, not this file.
_B, _T, _P = config.ball(), config.table(), config.robot_parts()["paddle"]


@dataclass
class BallParams:
    radius: float = _B["ball"]["diameter"] / 2  # m
    mass: float = _B["ball"]["mass"]  # kg
    air_density: float = _B["air_density"]  # kg/m^3
    drag_coeff: float = _B["ball"]["drag_coeff"]
    magnus_coeff: float = _B["ball"]["magnus_coeff"]  # C_M in F = 0.5 rho A r C_M (w x v)
    gravity: float = _B["gravity"]

    @property
    def k_drag(self) -> float:  # 1/m
        return 0.5 * self.air_density * math.pi * self.radius**2 * self.drag_coeff / self.mass

    @property
    def k_magnus(self) -> float:  # dimensionless (acceleration per (rad/s * m/s))
        return 0.5 * self.air_density * math.pi * self.radius**2 * self.radius * self.magnus_coeff / self.mass


@dataclass
class TableParams:
    center_x: float = _T["table"]["length"] / 2  # m, table centre in the env frame (net plane at x = center_x): near edge at x = 0
    center_y: float = _T["table"]["center_y"]
    height: float = _T["table"]["height"]
    length: float = _T["table"]["length"]  # along x
    width: float = _T["table"]["width"]  # along y
    restitution: float = _T["table"]["restitution"]
    friction: float = _T["table"]["friction"]
    net_height: float = _T["net"]["height"]
    net_overhang: float = _T["net"]["overhang"]
    net_half_thickness: float = _T["net"]["half_thickness"]
    net_restitution: float = _T["net"]["restitution"]
    net_friction: float = _T["net"]["friction"]
    cord_radius: float = _T["net"]["cord_radius"]
    cord_restitution: float = _T["net"]["cord_restitution"]
    cord_friction: float = _T["net"]["cord_friction"]
    post_radius: float = _T["net"]["post_radius"]
    post_restitution: float = _T["net"]["post_restitution"]
    post_friction: float = _T["net"]["post_friction"]


@dataclass
class PaddleParams:
    semi_x: float = _P["blade_length_mm"] / 2000  # m, blade half-length along the face frame x
    semi_z: float = _P["blade_width_mm"] / 2000  # m, blade half-width along z
    half_thickness: float = _P["blade_thickness_mm"] / 2000  # m, blade + rubbers
    restitution: float = _B["paddle_surface"]["restitution"]
    friction: float = _B["paddle_surface"]["friction"]
    rim_segments: int = _B["paddle_surface"]["rim_segments"]
    rim_restitution: float = _B["paddle_surface"]["rim_restitution"]
    rim_friction: float = _B["paddle_surface"]["rim_friction"]


@dataclass
class BodyParams:
    restitution: float = _B["robot_body"]["restitution"]
    friction: float = _B["robot_body"]["friction"]


@dataclass
class FloorParams:
    restitution: float = _B["floor"]["restitution"]
    friction: float = _B["floor"]["friction"]


def table_in_front(near_x: float = _T["table"]["near_edge_x"], center_y: float = _T["table"]["center_y"]) -> TableParams:
    """The table as the robot faces it: its near edge `near_x` in front of the station."""
    return TableParams(center_x=near_x + TableParams.length / 2, center_y=center_y)


# contact kinds, reported in ev["kind"] order of the candidate stack
FACE, RIM, BODY, TABLE, NET, CORD, FLOOR = range(7)

# ----------------------------------------------------------------------------- quaternion helpers (w, x, y, z)


def quat_mul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def quat_conj(q):
    return torch.cat([q[..., :1], -q[..., 1:]], -1)


def quat_rotate(q, v):
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def quat_rotate_inv(q, v):
    return quat_rotate(quat_conj(q), v)


def quat_to_rotvec(q):
    """Rotation vector (axis * angle) of a unit quaternion, shortest arc."""
    q = torch.where(q[..., :1] < 0, -q, q)
    xyz = q[..., 1:]
    s = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s, q[..., :1])
    scale = torch.where(s > 1e-9, angle / s.clamp_min(1e-12), torch.full_like(s, 2.0))
    return xyz * scale


def quat_from_rotvec(r):
    angle = r.norm(dim=-1, keepdim=True)
    half = 0.5 * angle
    k = torch.where(angle > 1e-9, torch.sin(half) / angle.clamp_min(1e-12), 0.5 - angle**2 / 48.0)
    return torch.cat([torch.cos(half), r * k], -1)


def _dot(a, b):
    return (a * b).sum(-1)


# ----------------------------------------------------------------------------- swept tests


def ray_capsule(o, d, a, b, R):
    """First fraction tau in [0, 1] at which the point o + tau*d enters the capsule (a, b, R).

    All arguments broadcast: o, d, a, b (..., 3); R (...). Returns (tau, normal) with tau = inf
    where there is no entry; normal is the outward surface normal at the entry point.
    A point starting inside the capsule does not count as an entry."""
    inf = torch.full((), math.inf, device=o.device, dtype=o.dtype)  # fill kernel, no host copy
    ba, oa = b - a, o - a
    baba, bard, baoa = _dot(ba, ba), _dot(ba, d), _dot(ba, oa)
    rdoa, oaoa, dd = _dot(d, oa), _dot(oa, oa), _dot(d, d).clamp_min(1e-18)
    # infinite cylinder: |(oa + t d) x ba|^2 = R^2 |ba|^2, a quadratic in t
    qa = baba * dd - bard * bard
    qb = baba * rdoa - baoa * bard
    qc = baba * oaoa - baoa * baoa - R * R * baba
    h = qb * qb - qa * qc
    t_cyl = (-qb - torch.sqrt(h.clamp_min(0))) / qa.clamp_min(1e-18)
    y = baoa + t_cyl * bard
    ok_cyl = (h >= 0) & (qa > 1e-9 * baba * dd) & (y > 0) & (y < baba) & (t_cyl >= 0) & (t_cyl <= 1)  # not parallel
    tau = torch.where(ok_cyl, t_cyl, inf)
    for c in (a, b):  # end caps (whole spheres: a sphere entry is always a capsule entry)
        oc = o - c
        qb2, qc2 = _dot(d, oc), _dot(oc, oc) - R * R
        h2 = qb2 * qb2 - dd * qc2
        t_s = (-qb2 - torch.sqrt(h2.clamp_min(0))) / dd
        ok_s = (h2 >= 0) & (qc2 > 0) & (t_s >= 0) & (t_s <= 1)
        tau = torch.minimum(tau, torch.where(ok_s, t_s, inf))
    P = o + torch.where(torch.isfinite(tau), tau, torch.zeros_like(tau))[..., None] * d
    t_ab = (_dot(P - a, ba) / baba.clamp_min(1e-18)).clamp(0, 1)
    n = P - (a + t_ab[..., None] * ba)
    n = n / n.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return tau, n


def load_capsules(path, body_names, device="cpu"):
    """Capsules from assets/capsules.json, indexed into `body_names` (the simulator's
    body order, e.g. robot.body_names). Bodies missing from `body_names` are skipped."""
    caps = json.loads(open(path).read())["capsules"]
    keep = [c for c in caps if c["body"] in body_names]
    t = lambda k: torch.tensor([c[k] for c in keep], dtype=torch.float32, device=device)  # noqa: E731
    return dict(
        body_index=torch.tensor([body_names.index(c["body"]) for c in keep], dtype=torch.long, device=device),
        a=t("a"), b=t("b"), radius=t("radius"), names=[c["body"] for c in keep],
    )


# ----------------------------------------------------------------------------- simulator


class BallSim:
    """N independent balls (one per env) on a table, hit by a moving paddle, touching the robot.

    Coefficients that are commonly randomized are stored per env and can be set with `set_params`.
    """

    INERTIA_FACTOR = 2.0 / 3.0  # hollow sphere: I = 2/3 m r^2

    def __init__(
        self,
        num_envs: int,
        device: str | torch.device = "cpu",
        ball: BallParams | None = None,
        table: TableParams | None = None,
        paddle: PaddleParams | None = None,
        body: BodyParams | None = None,
        floor: FloorParams | None = None,
        body_capsules: dict | None = None,
        max_substep: float = 0.0025,
    ):
        self.n = num_envs
        self.device = dev = torch.device(device)
        self.ball = ball or BallParams()
        self.table = table or TableParams()
        self.paddle = paddle or PaddleParams()
        self.body = body or BodyParams()
        self.floor = floor or FloorParams()
        self.max_substep = max_substep
        f = lambda v: torch.full((num_envs,), float(v), device=dev)  # noqa: E731
        self.k_drag = f(self.ball.k_drag)
        self.k_magnus = f(self.ball.k_magnus)
        self.table_e, self.table_mu = f(self.table.restitution), f(self.table.friction)
        self.paddle_e, self.paddle_mu = f(self.paddle.restitution), f(self.paddle.friction)
        self.rim_e, self.rim_mu = f(self.paddle.rim_restitution), f(self.paddle.rim_friction)
        self.body_e, self.body_mu = f(self.body.restitution), f(self.body.friction)
        self.net_e, self.net_mu = f(self.table.net_restitution), f(self.table.net_friction)
        self.floor_e, self.floor_mu = f(self.floor.restitution), f(self.floor.friction)
        self.g = torch.tensor([0.0, 0.0, -self.ball.gravity], device=dev)
        self.pos = torch.zeros(num_envs, 3, device=dev)
        self.vel = torch.zeros(num_envs, 3, device=dev)
        self.spin = torch.zeros(num_envs, 3, device=dev)
        self.active = torch.zeros(num_envs, dtype=torch.bool, device=dev)
        # constants built once: creating small tensors from host memory inside step() stalls the GPU
        self._up = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(num_envs, 3)
        P, T = self.paddle, self.table
        ang = torch.linspace(0, 2 * math.pi, P.rim_segments + 1, device=dev)
        ring = torch.stack([P.semi_x * torch.cos(ang), torch.zeros_like(ang), P.semi_z * torch.sin(ang)], -1)
        self._rim_a, self._rim_b = ring[:-1], ring[1:]  # (M,3) in the face frame
        y0, y1 = T.center_y - T.width / 2 - T.net_overhang, T.center_y + T.width / 2 + T.net_overhang
        top, h = T.height + T.net_height - T.cord_radius, T.height
        x = T.center_x
        self._net_a = torch.tensor([[x, y0, top], [x, y0, h], [x, y1, h]], device=dev)
        self._net_b = torch.tensor([[x, y1, top], [x, y0, top], [x, y1, top]], device=dev)
        self._net_r = torch.tensor([T.cord_radius, T.post_radius, T.post_radius], device=dev)
        self._net_e = torch.tensor([T.cord_restitution, T.post_restitution, T.post_restitution], device=dev)
        self._net_mu = torch.tensor([T.cord_friction, T.post_friction, T.post_friction], device=dev)
        self.caps = body_capsules
        if body_capsules is not None:
            self.caps = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in body_capsules.items()}

    # ---------------------------------------------------------------- state
    def reset(self, env_ids, pos, vel, spin=None):
        self.pos[env_ids] = pos
        self.vel[env_ids] = vel
        self.spin[env_ids] = 0.0 if spin is None else spin
        self.active[env_ids] = True

    def set_params(self, env_ids, **kw):
        """Per-env coefficients: k_drag, k_magnus, table_e/mu, paddle_e/mu, rim_e/mu, body_e/mu, net_e/mu, floor_e/mu."""
        for name, value in kw.items():
            getattr(self, name)[env_ids] = value

    # ---------------------------------------------------------------- physics
    def _accel(self, v, w):
        speed = v.norm(dim=-1, keepdim=True)
        return -self.k_drag[:, None] * speed * v + self.k_magnus[:, None] * torch.cross(w, v, dim=-1) + self.g

    def _flight(self, p, v, w, h):
        """RK2 (midpoint) step of length h (per env, shape (N,1))."""
        a0 = self._accel(v, w)
        v_mid = v + 0.5 * h * a0
        v_new = v + h * self._accel(v_mid, w)
        return p + h * 0.5 * (v + v_new), v_new

    def _impact(self, v, w, n, v_surf, e, mu):
        """Velocity/spin after an impact on a surface with outward normal n moving at v_surf.

        Returns (v_new, w_new, impulse_on_ball)."""
        m, r = self.ball.mass, self.ball.radius
        inertia = self.INERTIA_FACTOR * m * r * r
        v_rel = v - v_surf
        vn = _dot(v_rel, n)[..., None]
        jn = (-(1.0 + e[:, None]) * m * vn).clamp_min(0.0)  # only if approaching
        u = v_rel + torch.cross(w, -r * n, dim=-1)  # contact-point velocity relative to the surface
        ut = u - _dot(u, n)[..., None] * n
        j_grip = -ut * (m / (1.0 + m * r * r / inertia))  # impulse that stops the slip (rolling)
        j_slide = -mu[:, None] * jn * ut / ut.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        grip = j_grip.norm(dim=-1, keepdim=True) <= mu[:, None] * jn
        jt = torch.where(grip, j_grip, j_slide)
        j = jn * n + jt
        return v + j / m, w + torch.cross(-r * n, jt, dim=-1) / inertia, j

    @staticmethod
    def _frame_motion(p0, q0, p1, q1, dt):
        """Pose interpolator and rigid velocity of frames moving from (p0,q0) to (p1,q1) over dt."""
        dq = quat_to_rotvec(quat_mul(q1, quat_conj(q0)))

        def at(s):  # s: float or tensor broadcastable to p0[..., :1]
            return p0 + s * (p1 - p0), quat_mul(quat_from_rotvec(dq * s), q0)

        return at, (p1 - p0) / dt, dq / dt

    def step(self, dt, face0, face1, bodies0=None, bodies1=None) -> dict:
        """Advance all active balls by dt while the paddle face (and robot bodies) move.

        face0/face1: (pos (N,3), quat wxyz (N,4)) of the `right_paddle_face` frame, world.
        bodies0/bodies1: (pos (N,B,3), quat wxyz (N,B,4)) of all robot bodies, world; required when
        the simulator was built with body_capsules (whose body_index points into B).
        """
        N, dev = self.n, self.device
        r = self.ball.radius
        T, P = self.table, self.paddle
        n_sub = max(1, math.ceil(dt / self.max_substep - 1e-9))
        h = dt / n_sub
        hh = torch.full((N, 1), h, device=dev)
        inf = torch.full((N,), math.inf, device=dev)
        zeros3 = torch.zeros(N, 3, device=dev)

        face_at, v_face, w_face = self._frame_motion(*face0, *face1, dt)
        caps = self.caps
        if caps is not None:
            bi = caps["body_index"]
            body_at, v_body, w_body = self._frame_motion(bodies0[0][:, bi], bodies0[1][:, bi], bodies1[0][:, bi], bodies1[1][:, bi], dt)
            cap_a, cap_b, cap_R = caps["a"][None], caps["b"][None], (caps["radius"] + r)[None]

        ev = {
            "paddle_hit": torch.zeros(N, dtype=torch.bool, device=dev),  # face or rim
            "rim_hit": torch.zeros(N, dtype=torch.bool, device=dev),
            "paddle_hit_local": zeros3.clone(),  # ball centre at contact, face frame
            "paddle_hit_speed": torch.zeros(N, device=dev),  # |ball - paddle surface| velocity, before
            "paddle_normal_w": zeros3.clone(),  # contact normal (toward the ball)
            "paddle_surface_vel_w": zeros3.clone(),  # paddle surface velocity at the contact
            "paddle_impulse_w": zeros3.clone(),  # impulse ON the paddle (reaction)
            "paddle_contact_w": zeros3.clone(),
            "body_hit": torch.zeros(N, dtype=torch.bool, device=dev),
            "body_hit_index": torch.full((N,), -1, dtype=torch.long, device=dev),  # into the robot body list
            "body_impulse_w": zeros3.clone(),
            "body_contact_w": zeros3.clone(),
            "body_normal_w": zeros3.clone(),  # contact normal (toward the ball)
            "body_surface_vel_w": zeros3.clone(),  # body surface velocity at the contact
            "body_ball_vel_before": zeros3.clone(),  # ball velocity just before the contact
            "table_hit": torch.zeros(N, dtype=torch.bool, device=dev),
            "table_hit_side": torch.zeros(N, dtype=torch.long, device=dev),  # -1 near (x < net), +1 far
            "table_hit_point": zeros3.clone(),
            "net_hit": torch.zeros(N, dtype=torch.bool, device=dev),  # mesh, cord or post
            "net_cord_hit": torch.zeros(N, dtype=torch.bool, device=dev),
            "floor_hit": torch.zeros(N, dtype=torch.bool, device=dev),
        }
        act = self.active[:, None]
        D = r + P.half_thickness
        x_net = T.center_x

        for k in range(n_sub):
            s0, s1 = k / n_sub, (k + 1) / n_sub
            p0, v0, w0 = self.pos, self.vel, self.spin
            p1, v1 = self._flight(p0, v0, w0, hh)
            seg = p1 - p0
            # Each candidate: tau (N,), normal (N,3), surface velocity (N,3), e (N,), mu (N,)
            cand = []

            # --- paddle face and rim, in the face frame
            pf0, qf0 = face_at(s0)
            pf1, qf1 = face_at(s1)
            l0 = quat_rotate_inv(qf0, p0 - pf0)
            l1 = quat_rotate_inv(qf1, p1 - pf1)
            side = torch.where(l0[:, 1] >= 0, 1.0, -1.0)
            y0, y1 = side * l0[:, 1], side * l1[:, 1]
            tau_f = torch.where((y0 >= D - 1e-6) & (y1 < D), (y0 - D) / (y0 - y1).clamp_min(1e-12), inf)
            lc = l0 + tau_f.clamp(0, 1)[:, None] * (l1 - l0)
            tau_f = torch.where((lc[:, 0] / P.semi_x) ** 2 + (lc[:, 2] / P.semi_z) ** 2 <= 1.0, tau_f, inf)
            n_face_l = torch.stack([torch.zeros_like(side), side, torch.zeros_like(side)], -1)
            tau_r, n_rim_l = ray_capsule(l0[:, None], (l1 - l0)[:, None], self._rim_a[None], self._rim_b[None],
                                         torch.full((1, P.rim_segments), P.half_thickness + r, device=dev))
            tau_r, ir = tau_r.min(-1)
            n_rim_l = n_rim_l[torch.arange(N, device=dev), ir]

            def paddle_cand(tau, n_local, e, mu):
                pfh, qfh = face_at((s0 + tau.clamp(0, 1) * (s1 - s0))[:, None])
                nrm = quat_rotate(qfh, n_local)
                contact = p0 + tau.clamp(0, 1)[:, None] * seg - r * nrm
                return tau, nrm, v_face + torch.cross(w_face, contact - pfh, dim=-1), e, mu

            cand.append(paddle_cand(tau_f, n_face_l, self.paddle_e, self.paddle_mu))
            cand.append(paddle_cand(tau_r, n_rim_l, self.rim_e, self.rim_mu))

            # --- robot body capsules, each in its link frame
            if caps is not None:
                bp0, bq0 = body_at(s0)
                bp1, bq1 = body_at(s1)
                o = quat_rotate_inv(bq0, p0[:, None] - bp0)
                d = quat_rotate_inv(bq1, p1[:, None] - bp1) - o
                tau_b, n_b = ray_capsule(o, d, cap_a, cap_b, cap_R)
                tau_b, ib = tau_b.min(-1)
                ar = torch.arange(N, device=dev)
                sb = (s0 + tau_b.clamp(0, 1) * (s1 - s0))[:, None, None]
                bph, bqh = body_at(sb)
                bph, bqh = bph[ar, ib], bqh[ar, ib]
                nrm = quat_rotate(bqh, n_b[ar, ib])
                contact = p0 + tau_b.clamp(0, 1)[:, None] * seg - r * nrm
                vs = v_body[ar, ib] + torch.cross(w_body[ar, ib], contact - bph, dim=-1)
                cand.append((tau_b, nrm, vs, self.body_e, self.body_mu))
                body_cap = ib
            else:
                cand.append((inf, zeros3, zeros3, self.body_e, self.body_mu))
                body_cap = torch.zeros(N, dtype=torch.long, device=dev)

            # --- table top (from above, inside the rectangle)
            f0, f1 = p0[:, 2] - r - T.height, p1[:, 2] - r - T.height
            tau_t = torch.where((f0 >= 0) & (f1 < 0), f0 / (f0 - f1).clamp_min(1e-12), inf)
            pt = p0 + tau_t.clamp(0, 1)[:, None] * seg
            on_table = ((pt[:, 0] - T.center_x).abs() <= T.length / 2) & ((pt[:, 1] - T.center_y).abs() <= T.width / 2)
            cand.append((torch.where(on_table, tau_t, inf), self._up, zeros3, self.table_e, self.table_mu))

            # --- net mesh panel: a thin vertical slab below the cord
            Dn = r + T.net_half_thickness
            sx = torch.where(p0[:, 0] >= x_net, 1.0, -1.0)
            x0, x1 = sx * (p0[:, 0] - x_net), sx * (p1[:, 0] - x_net)
            tau_n = torch.where((x0 >= Dn - 1e-6) & (x1 < Dn), (x0 - Dn) / (x0 - x1).clamp_min(1e-12), inf)
            pn = p0 + tau_n.clamp(0, 1)[:, None] * seg
            in_panel = (pn[:, 2] >= T.height) & (pn[:, 2] <= T.height + T.net_height - 2 * T.cord_radius) & (
                (pn[:, 1] - T.center_y).abs() <= T.width / 2 + T.net_overhang
            )
            n_net = torch.stack([sx, torch.zeros_like(sx), torch.zeros_like(sx)], -1)
            cand.append((torch.where(in_panel, tau_n, inf), n_net, zeros3, self.net_e, self.net_mu))

            # --- net cord and posts (static capsules)
            tau_c, n_c = ray_capsule(p0[:, None], seg[:, None], self._net_a[None], self._net_b[None], (self._net_r + r)[None])
            tau_c, ic = tau_c.min(-1)
            cand.append((tau_c, n_c[torch.arange(N, device=dev), ic], zeros3, self._net_e[ic], self._net_mu[ic]))

            # --- floor
            g0, g1 = p0[:, 2] - r, p1[:, 2] - r
            cand.append((torch.where((g0 >= 0) & (g1 < 0), g0 / (g0 - g1).clamp_min(1e-12), inf), self._up, zeros3, self.floor_e, self.floor_mu))

            # --- earliest contact per env
            taus = torch.stack([c[0] for c in cand], -1)
            tau, kind = taus.min(-1)
            hit = torch.isfinite(tau) & self.active
            tau = torch.where(hit, tau, torch.ones_like(tau))
            pick = lambda i: torch.stack([c[i] for c in cand], 1)[torch.arange(N, device=dev), kind]  # noqa: E731
            nrm, vs, e, mu = pick(1), pick(2), pick(3), pick(4)
            ph = p0 + tau[:, None] * seg
            vh = v0 + tau[:, None] * (v1 - v0)
            v_new, w_new, j = self._impact(vh, w0, nrm, vs, e, mu)
            ph = ph + 1e-5 * nrm  # step off the surface along the normal
            contact = ph - r * nrm

            # events (masked updates: `if mask.any()` would force a GPU->CPU sync)
            is_pad = hit & ((kind == FACE) | (kind == RIM))
            ev["paddle_hit"] |= is_pad
            ev["rim_hit"] |= hit & (kind == RIM)
            lh = l0 + tau[:, None] * (l1 - l0)
            for key, val in (("paddle_hit_local", lh), ("paddle_normal_w", nrm), ("paddle_surface_vel_w", vs),
                             ("paddle_impulse_w", -j), ("paddle_contact_w", contact)):
                ev[key] = torch.where(is_pad[:, None], val, ev[key])
            ev["paddle_hit_speed"] = torch.where(is_pad, (vh - vs).norm(dim=-1), ev["paddle_hit_speed"])
            is_body = hit & (kind == BODY)
            ev["body_hit"] |= is_body
            if caps is not None:
                ev["body_hit_index"] = torch.where(is_body, caps["body_index"][body_cap], ev["body_hit_index"])
            ev["body_impulse_w"] = torch.where(is_body[:, None], -j, ev["body_impulse_w"])
            ev["body_contact_w"] = torch.where(is_body[:, None], contact, ev["body_contact_w"])
            ev["body_normal_w"] = torch.where(is_body[:, None], nrm, ev["body_normal_w"])
            ev["body_surface_vel_w"] = torch.where(is_body[:, None], vs, ev["body_surface_vel_w"])
            ev["body_ball_vel_before"] = torch.where(is_body[:, None], vh, ev["body_ball_vel_before"])
            is_table = hit & (kind == TABLE)
            ev["table_hit"] |= is_table
            ev["table_hit_side"] = torch.where(is_table, torch.where(ph[:, 0] < x_net, -1, 1), ev["table_hit_side"])
            ev["table_hit_point"] = torch.where(is_table[:, None], ph, ev["table_hit_point"])
            ev["net_hit"] |= hit & ((kind == NET) | (kind == CORD))
            ev["net_cord_hit"] |= hit & (kind == CORD) & (ic == 0)
            ev["floor_hit"] |= hit & (kind == FLOOR)

            # remainder of the substep in free flight
            p_rest, v_rest = self._flight(ph, v_new, w_new, (1.0 - tau[:, None]) * hh)
            # in place, so a captured CUDA graph reads and writes the same state buffers
            new_p = torch.where(act, torch.where(hit[:, None], p_rest, p1), self.pos)
            new_v = torch.where(act, torch.where(hit[:, None], v_rest, v1), self.vel)
            new_w = torch.where(act, torch.where(hit[:, None], w_new, w0), self.spin)
            self.pos.copy_(new_p)
            self.vel.copy_(new_v)
            self.spin.copy_(new_w)
        return ev

    def compiled_step(self):
        """`step` fused by torch.compile: ~10x faster (0.8 ms vs 8 ms per 200 Hz step at 4096 envs,
        RTX 5090), because the eager step is launch-bound. Compiles on the first call (~20 s; inductor
        caches it on disk). Same contacts as `step`; positions agree to float32 rounding (1e-7 m)."""
        return torch.compile(self.step)

    def graphed_step(self, dt):
        """`step` for a fixed dt, captured as one CUDA graph on first use and replayed after.

        The step is launch-bound (hundreds of small kernels), so replaying one graph is much cheaper.
        Returns a function with step's signature (minus dt). The returned event tensors are reused:
        read them before the next call. State edits (reset, set_params) work as usual."""
        holder = {}

        def flat(face0, face1, bodies0, bodies1):
            return [*face0, *face1, *(bodies0 or ()), *(bodies1 or ())]

        def run(face0, face1, bodies0=None, bodies1=None):
            if not holder:
                inputs = [t.clone() for t in flat(face0, face1, bodies0, bodies1)]
                body = bodies0 is not None

                def call():
                    return self.step(dt, (inputs[0], inputs[1]), (inputs[2], inputs[3]),
                                     (inputs[4], inputs[5]) if body else None, (inputs[6], inputs[7]) if body else None)

                saved = (self.pos.clone(), self.vel.clone(), self.spin.clone())
                side = torch.cuda.Stream(device=self.device)
                side.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(side):  # warm-up (allocations) outside the capture
                    for _ in range(3):
                        call()
                torch.cuda.current_stream(self.device).wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = call()
                for buf, val in zip((self.pos, self.vel, self.spin), saved):  # undo the warm-up steps
                    buf.copy_(val)
                holder.update(graph=graph, inputs=inputs, out=out)
            for dst, src in zip(holder["inputs"], flat(face0, face1, bodies0, bodies1)):
                dst.copy_(src)
            holder["graph"].replay()
            return holder["out"]

        return run
