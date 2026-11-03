"""The HITTER planner and the evaluation's footwork search for ONE ball at a time, fast enough to run online (numba, CPU).

pingpong/planner/hitter_planner.py plans thousands of balls at once on a GPU; for one ball it takes seconds (its loops are
launch-bound). This is the same planner for a single ball, as a robot needs it: the ball's predicted flight (BallSim's flight
model and table bounce), the swing choice (nearest stroke type, slowest tempo that fits), the racket target (the first flight
time of the aim that clears the net; the push's own rule) and the footwork search of scripts/main/eval_closed_loop.py
(plan_at: a step forward / back per hitting plane, the reach box, the side step beyond lat_comfort), with the planner options of
PlannerCfg and the evaluation (exclude / fallback / last / late types, speed cap, box margin, ...). In float64 (the batch planner
works in float32): the choices agree except at their boundaries (scripts/checks/check_fast_planner.py measures it).

Differences by design, none affecting a valid plan: the flight is predicted once per ball state and every hitting plane is
looked up in it (the batch planner simulates it again per footwork step); a ball that touches the net, the floor or the far half
is not simulated further (no crossing after it is valid anyway); racket targets are computed only for the swings the search
looks at, and a regular swing's flight times only up to the first that clears the net (the batch planner tries all of them and
keeps that one).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

from pingpong.ball.ball_physics import BallParams, BallSim, PaddleParams
from pingpong.planner.hitter_planner import PlannerCfg, SwingLibrary

H = 0.002  # the planner's prediction step (PlannerCfg.dt)


# ----------------------------------------------------------------------------------------------------------- flight (numba)
@njit(cache=True, nogil=True)
def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, nogil=True)
def _accel(v, w, kd, km, g):
    s = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    return np.array([-kd * s * v[0] + km * (w[1] * v[2] - w[2] * v[1]),
                     -kd * s * v[1] + km * (w[2] * v[0] - w[0] * v[2]),
                     -kd * s * v[2] + km * (w[0] * v[1] - w[1] * v[0]) - g])


@njit(cache=True, nogil=True)
def _rk2(p, v, w, h, kd, km, g):
    a0 = _accel(v, w, kd, km, g)
    vm = v + 0.5 * h * a0
    vn = v + h * _accel(vm, w, kd, km, g)
    return p + h * 0.5 * (v + vn), vn


@njit(cache=True, nogil=True)
def fly(p, v, w, t, kd, km, g):
    """HitterPlanner.fly for one ball: free flight for t seconds, 2 ms RK2 midpoint steps (the last one shorter)."""
    n = int(math.ceil(t / H))
    for i in range(n):
        hh = min(max(t - i * H, 0.0), H)
        p, v = _rk2(p, v, w, hh, kd, km, g)
    return p, v


@njit(cache=True, nogil=True)
def shoot(p0, w, goal, t, iters, kd, km, g):
    """HitterPlanner.shoot: the velocity leaving p0 that reaches goal after t (fixed-point shooting with the flight model)."""
    v = (goal - p0) / t - 0.5 * np.array([0.0, 0.0, -g]) * t
    for _ in range(iters):
        pe, _ = fly(p0, v, w, t, kd, km, g)
        v = v + (goal - pe) / t
    return v


@njit(cache=True, nogil=True)
def net_clear(p0, v0, w, x_net, kd, km, g):
    """HitterPlanner.net_clear: the ball centre's height and side where its flight crosses the net plane (-inf: never)."""
    p, v = p0.copy(), v0.copy()
    for _ in range(int(1.5 / H)):
        pn, vn = _rk2(p, v, w, H, kd, km, g)
        if p[0] < x_net and pn[0] >= x_net:
            a = (x_net - p[0]) / max(pn[0] - p[0], 1e-9)
            return p[2] + a * (pn[2] - p[2]), p[1] + a * (pn[1] - p[1])
        p, v = pn, vn
    return -np.inf, 0.0


@njit(cache=True, nogil=True)
def _impact(v, w, n, e, mu, m, r, inertia):
    """BallSim._impact on a fixed surface (normal n): grip (rolling) or slide (Nakashima)."""
    vn = v[0] * n[0] + v[1] * n[1] + v[2] * n[2]
    jn = max(-(1.0 + e) * m * vn, 0.0)
    rn = -r * n
    u = v + np.array([w[1] * rn[2] - w[2] * rn[1], w[2] * rn[0] - w[0] * rn[2], w[0] * rn[1] - w[1] * rn[0]])
    un = u[0] * n[0] + u[1] * n[1] + u[2] * n[2]
    ut = u - un * n
    j_grip = -ut * (m / (1.0 + m * r * r / inertia))
    utn = math.sqrt(ut[0] ** 2 + ut[1] ** 2 + ut[2] ** 2)
    j_slide = -mu * jn * ut / max(utn, 1e-9)
    jt = j_grip if math.sqrt(j_grip[0] ** 2 + j_grip[1] ** 2 + j_grip[2] ** 2) <= mu * jn else j_slide
    j = jn * n + jt
    dw = np.array([rn[1] * jt[2] - rn[2] * jt[1], rn[2] * jt[0] - rn[0] * jt[2], rn[0] * jt[1] - rn[1] * jt[0]]) / inertia
    return v + j / m, w + dw


@njit(cache=True, nogil=True)
def _seg_capsule(o, d, a, b, R):
    """ray_capsule for one point / capsule: the first fraction in [0, 1] at which o + tau d enters it (inf: none)."""
    ba, oa = b - a, o - a
    baba = _dot(ba, ba)
    bard = _dot(ba, d)
    baoa = _dot(ba, oa)
    rdoa = _dot(d, oa)
    oaoa = _dot(oa, oa)
    dd = max(_dot(d, d), 1e-18)
    qa = baba * dd - bard * bard
    qb = baba * rdoa - baoa * bard
    qc = baba * oaoa - baoa * baoa - R * R * baba
    h = qb * qb - qa * qc
    tau = np.inf
    t_cyl = (-qb - math.sqrt(max(h, 0.0))) / max(qa, 1e-18)
    y = baoa + t_cyl * bard
    if h >= 0 and qa > 1e-9 * baba * dd and 0 < y < baba and 0 <= t_cyl <= 1:
        tau = t_cyl
    for c in (a, b):
        oc = o - c
        qb2 = _dot(d, oc)
        qc2 = _dot(oc, oc) - R * R
        h2 = qb2 * qb2 - dd * qc2
        t_s = (-qb2 - math.sqrt(max(h2, 0.0))) / dd
        if h2 >= 0 and qc2 > 0 and 0 <= t_s <= 1:
            tau = min(tau, t_s)
    return tau


@njit(cache=True, nogil=True)
def predict_traj(p, v, w, prior_bounces, horizon, C, caps):
    """BallSim without a paddle or robot, 2 ms steps, as HitterPlanner.predict sees it. Returns per step (n_steps, 15):
    t_before, p_before (3), p_after (3), v_before (3), v_after (3), w_after... packed as [t, p0(3), p1(3), v0(3), v1(3), ok, -]
    and the spin after each step (n_steps, 3). `ok`: a crossing in this step is valid (exactly one bounce on our half so far,
    none in this very step, nothing else touched). Stops at anything but our table half (the rest cannot be valid).
    C: kd, km, g, r, m, inertia, table centre x / y, height, length, width, e, mu, net half thickness + r, panel top."""
    kd, km, g, r, m, inertia = C[0], C[1], C[2], C[3], C[4], C[5]
    cx, cy, th, tl, tw, te, tmu, dn, ptop, ovh = C[6], C[7], C[8], C[9], C[10], C[11], C[12], C[13], C[14], C[15]
    n = int(horizon / H)
    out = np.zeros((n, 15))
    spin = np.zeros((n, 3))
    near_b = prior_bounces
    t = 0.0
    up = np.array([0.0, 0.0, 1.0])
    k = 0
    for k in range(n):
        p1, v1 = _rk2(p, v, w, H, kd, km, g)
        seg = p1 - p
        # candidates (BallSim.step): table top (from above, inside the rectangle), net panel, cord / posts, floor
        tau_t = np.inf
        f0, f1 = p[2] - r - th, p1[2] - r - th
        if f0 >= 0 and f1 < 0:
            tt = f0 / max(f0 - f1, 1e-12)
            pt = p + min(max(tt, 0.0), 1.0) * seg
            if abs(pt[0] - cx) <= tl / 2 and abs(pt[1] - cy) <= tw / 2:
                tau_t = tt
        sx = 1.0 if p[0] >= cx else -1.0
        x0, x1 = sx * (p[0] - cx), sx * (p1[0] - cx)
        tau_n = np.inf
        if x0 >= dn - 1e-6 and x1 < dn:
            tn = (x0 - dn) / max(x0 - x1, 1e-12)
            pn = p + min(max(tn, 0.0), 1.0) * seg
            if th <= pn[2] <= ptop and abs(pn[1] - cy) <= tw / 2 + ovh:
                tau_n = tn
        for c in range(caps.shape[0]):
            tau_n = min(tau_n, _seg_capsule(p, seg, caps[c, 0:3], caps[c, 3:6], caps[c, 6] + r))
        g0, g1 = p[2] - r, p1[2] - r
        tau_f = g0 / max(g0 - g1, 1e-12) if (g0 >= 0 and g1 < 0) else np.inf
        tau = min(tau_t, tau_n, tau_f)
        ours = False
        if tau == np.inf:
            pn_, vn_, wn_ = p1, v1, w
        elif tau == tau_t:
            vh = v + tau * (v1 - v)
            vb, wb = _impact(vh, w, up, te, tmu, m, r, inertia)
            ph = p + tau * seg + 1e-5 * up
            if ph[0] < cx:
                ours = True
            else:  # the far half: never valid from here on
                out[k, 0], out[k, 1:4], out[k, 4:7], out[k, 7:10], out[k, 10:13], out[k, 13] = t, p, ph, v, vb, 0.0
                spin[k] = wb
                return out[:k + 1], spin[:k + 1]
            pn_, vn_ = _rk2(ph, vb, wb, (1.0 - tau) * H, kd, km, g)
            wn_ = wb
        else:  # net or floor: the plan is invalid from here on
            out[k, 0], out[k, 1:4], out[k, 4:7], out[k, 7:10], out[k, 10:13], out[k, 13] = t, p, p1, v, v1, 0.0
            spin[k] = w
            return out[:k + 1], spin[:k + 1]
        if ours:
            near_b += 1
        okk = 1.0 if (near_b == 1 and not ours) else 0.0
        out[k, 0], out[k, 1:4], out[k, 4:7], out[k, 7:10], out[k, 10:13], out[k, 13] = t, p, pn_, v, vn_, okk
        spin[k] = wn_
        p, v, w = pn_, vn_, wn_
        t += H
        if p[0] < -1.0:  # past every hitting plane
            return out[:k + 1], spin[:k + 1]
    return out[:k + 1], spin[:k + 1]


@njit(cache=True, nogil=True)
def crossing(traj, spin, X):
    """The first crossing of the plane x = X (from the far side): valid, t, position, velocity, spin."""
    for k in range(traj.shape[0]):
        x0, x1 = traj[k, 1], traj[k, 4]
        if x0 > X and x1 <= X:
            a = (x0 - X) / max(x0 - x1, 1e-9)
            return (traj[k, 13] > 0.5, traj[k, 0] + a * H, traj[k, 1:4] + a * (traj[k, 4:7] - traj[k, 1:4]),
                    traj[k, 7:10] + a * (traj[k, 10:13] - traj[k, 7:10]), spin[k].copy())
    return False, np.nan, np.zeros(3), np.zeros(3), np.zeros(3)


@njit(cache=True, nogil=True)
def racket(v_out, v_in, w_in, e, r, match):
    """HitterPlanner._racket: face normal and racket velocity that turn (v_in, w_in) into v_out."""
    dv = v_out - v_in
    nrm = dv / max(math.sqrt(_dot(dv, dv)), 1e-9)
    v_rn = (_dot(v_out, nrm) + e * _dot(v_in, nrm)) / (1.0 + e)
    v_r = v_rn * nrm
    if match:
        rn = -r * nrm
        u = v_in + np.array([w_in[1] * rn[2] - w_in[2] * rn[1], w_in[2] * rn[0] - w_in[0] * rn[2], w_in[0] * rn[1] - w_in[1] * rn[0]])
        v_r = v_r + (u - _dot(u, nrm) * nrm)
    return nrm, v_r


@njit(cache=True, nogil=True)
def racket_target_core(p_hit, v_in, w_in, goal, cands, push, cap, v_clip, push_ratio, z_top, cy, y_lim, x_net, e, r, match,
                       shoot_iters, kd, km, g):
    """The flight-time choice of HitterPlanner.racket_target for one ball. Regular swing (push False): the first candidate (in
    preference order) that clears the net and, with a speed cap (cap > 0), is slow enough; else the slowest that clears.
    Push: of the candidates that clear the net, the racket velocity nearest the clip's (push_ratio > 0: the speed nearest
    push_ratio x the clip's). Returns found, v_out, flight time."""
    w_out = w_in  # match_tangential keeps the spin (no slip)
    best_v, best_t, found = np.zeros(3), np.nan, False
    slow_v, slow_t, slow_s = np.zeros(3), np.nan, np.inf
    best_cost = np.inf
    for i in range(cands.shape[0]):
        tt = cands[i]
        v_o = shoot(p_hit, w_out, goal, tt, shoot_iters, kd, km, g)
        z_net, y_net = net_clear(p_hit, v_o, w_out, x_net, kd, km, g)
        ok = z_net >= z_top and abs(y_net - cy) <= y_lim
        if not ok:
            continue
        _, v_r = racket(v_o, v_in, w_in, e, r, match)
        if not push:
            s = math.sqrt(_dot(v_r, v_r))
            if cap > 0:
                if s < slow_s:
                    slow_v, slow_t, slow_s = v_o, tt, s
                if s > cap:
                    continue
            return True, v_o, tt
        cost = abs(math.sqrt(_dot(v_r, v_r)) - push_ratio * math.sqrt(_dot(v_clip, v_clip))) if push_ratio > 0 else math.sqrt(_dot(v_r - v_clip, v_r - v_clip))
        if cost < best_cost:
            best_v, best_t, best_cost, found = v_o, tt, cost, True
    if not push and cap > 0 and np.isfinite(slow_s):
        return True, slow_v, slow_t
    return found, best_v, best_t


# ----------------------------------------------------------------------------------------------------------- the planner
class FastPlanner:
    """HitterPlanner + the evaluation's footwork search, for one ball. Options as eval_closed_loop.py's flags."""

    def __init__(self, cfg: PlannerCfg, reach=(0.25, -0.30, 0.10), fw=(0.3, 0.4), dx_grid=None, lat_comfort=0.15,
                 last_types=(), late_types=(), avoid_late=False, box_margin=0.0, nearest_type_only=False, fw_fast=None, fast_tempo=1.0):
        self.cfg = c = cfg
        self.sw = sw = SwingLibrary(c.swings_npz, "cpu")
        lib = np.load(c.swings_npz)
        self.names, self.type_names = sw.names, sw.type_names
        self.S = len(self.names)
        f64 = lambda x: x.numpy().astype(np.float64)  # noqa: E731
        self.pos, self.vel, self.sign = f64(sw.pos), f64(sw.vel), f64(sw.sign)
        self.lead, self.tempo = f64(sw.lead), f64(sw.tempo)
        self.seg_type, self.role = sw.seg_type.numpy(), sw.role.numpy()
        self.strike_idx = lib["strike_idx"].astype(int)
        self.T = T = c.table()
        b, pp = c.ball, c.paddle
        self.kd, self.km, self.g, self.r = b.k_drag, b.k_magnus, b.gravity, b.radius
        self.D, self.e = b.radius + pp.half_thickness, pp.restitution
        self.C = np.array([b.k_drag, b.k_magnus, b.gravity, b.radius, b.mass, BallSim.INERTIA_FACTOR * b.mass * b.radius ** 2,
                           T.center_x, T.center_y, T.height, T.length, T.width, T.restitution, T.friction,
                           b.radius + T.net_half_thickness, T.height + T.net_height - 2 * T.cord_radius, T.net_overhang])
        y0, y1 = T.center_y - T.width / 2 - T.net_overhang, T.center_y + T.width / 2 + T.net_overhang
        top, h = T.height + T.net_height - T.cord_radius, T.height
        x = T.center_x
        self.caps = np.array([[x, y0, top, x, y1, top, T.cord_radius], [x, y0, h, x, y0, top, T.post_radius],
                              [x, y1, h, x, y1, top, T.post_radius]])
        self.z_top = T.height + T.net_height + b.radius + c.net_margin
        self.y_lim = T.width / 2 + T.net_overhang
        self.land = np.array([T.center_x - T.length / 2 + c.land_frac * T.length, c.land_y, T.height + b.radius])
        # exclusions / fallbacks / pass order (by stroke type name)
        tix = {nm: k for k, nm in enumerate(self.type_names)}
        self.excl = np.array([self.type_names[t] in c.exclude_types or self.names[s] in c.exclude_swings
                              for s, t in enumerate(self.seg_type)])
        self.fb = (self.role == 1) | np.isin(self.seg_type, [tix[t] for t in c.fallback_types])
        self.push_aim = (self.role == 1) | np.isin(self.seg_type, [tix[t] for t in c.push_aim_types])
        self.lat, self.lo, self.hi = reach
        self.fw = tuple(fw)
        # per swing step limits: the fast tempos (above fast_tempo) get fw_fast when given (eval_closed_loop.py --fw_fast)
        fast = self.tempo > fast_tempo + 1e-6
        self.fwx = np.where(fast, fw_fast[0], self.fw[0]) if fw_fast else np.full(len(self.tempo), float(self.fw[0]))
        self.fwy = np.where(fast, fw_fast[1], self.fw[1]) if fw_fast else np.full(len(self.tempo), float(self.fw[1]))
        if dx_grid is None:
            gr = [0.0]
            for i in range(1, int(self.fw[0] / 0.1 + 1e-6) + 1):
                gr += [round(0.1 * i, 6), -round(0.1 * i, 6)]
            if abs(self.fw[0] - round(self.fw[0], 1)) > 1e-6:
                gr += [self.fw[0], -self.fw[0]]
            dx_grid = gr
        self.dx_grid = list(dx_grid)
        self.lat_comfort = lat_comfort
        n_types = int(self.seg_type.max()) + 1
        kept = [k for k in range(n_types) if bool(((self.seg_type == k) & ~self.excl).any())]
        has_push = bool((self.fb & ~self.excl).any())
        passes = [((0,), None), ((1,), None)] if has_push else [((0, 1), None)]
        if not nearest_type_only:
            passes += [((0, 1), [k]) for k in kept]
        if last_types:
            first = [k for k in kept if k not in [tix[t] for t in last_types]]
            passes = [((0, 1), tuple(first)), ((0, 1), first)] + passes
        self.passes = passes
        self.late_first = [((0, 1), tuple(tix[t] for t in late_types if tix[t] in kept))] if late_types else []
        self.avoid_late = avoid_late
        self.conds = ([(box_margin, not avoid_late)] if box_margin > 0 else []) + [(0.0, not avoid_late)] + ([(0.0, True)] if avoid_late else [])

    # ---- one plan call (HitterPlanner.plan) at a footwork step dx ----------------------------------------------------
    def _target(self, s, hit, aim_u, goal=None, ft_pref=None):
        """racket_target for swing s at crossing hit = (valid, t, p, v, w)."""
        c, T = self.cfg, self.T
        _, _, p_hit, v_in, w_in = hit
        push = bool(self.push_aim[s]) and goal is None
        if goal is not None:
            ft0 = c.flight_times[0] if (ft_pref is None or not np.isfinite(ft_pref)) else float(ft_pref)
            offs = c.flight_time_offsets if c.random_aim else tuple(f - c.flight_times[0] for f in c.flight_times)
            cands = np.array([max(ft0 + o, 0.25) for o in offs])
            goal = np.asarray(goal, float)
        elif c.random_aim:
            goal = np.array([T.center_x - T.length / 2 + (c.land_frac_range[0] + (c.land_frac_range[1] - c.land_frac_range[0]) * aim_u[0]) * T.length,
                             T.center_y + c.land_y_range[0] + (c.land_y_range[1] - c.land_y_range[0]) * aim_u[1], self.land[2]])
            ft0 = c.flight_time_range[0] + (c.flight_time_range[1] - c.flight_time_range[0]) * aim_u[2]
            cands = np.array([max(ft0 + o, 0.25) for o in c.flight_time_offsets])
        else:
            goal = self.land.copy()
            cands = np.array(c.flight_times, float)
        if push:
            frac = c.push_land_frac_range[0] + (c.push_land_frac_range[1] - c.push_land_frac_range[0]) * aim_u[3] if c.random_aim else c.push_land_frac
            goal = np.array([T.center_x - T.length / 2 + frac * T.length, goal[1], goal[2]])
            cands = np.array(c.push_flight_times, float)
        cap = c.speed_cap * math.sqrt(self.vel[s] @ self.vel[s]) if c.speed_cap > 0 else 0.0
        found, v_o, ft = racket_target_core(p_hit, v_in, w_in, goal, cands, push, cap, self.vel[s], c.push_speed_ratio, self.z_top,
                                            T.center_y, self.y_lim, T.center_x, self.e, self.r, c.velocity_mode == "match_tangential",
                                            c.shoot_iters, self.kd, self.km, self.g)
        n, v_r = racket(v_o, v_in, w_in, self.e, self.r, c.velocity_mode == "match_tangential")
        p_face = p_hit - self.D * n if c.contact_offset else p_hit.copy()
        return dict(valid=found, p_face=p_face, v_racket=v_r, normal=n, v_out=v_o, flight_time=ft, land=goal)

    def _choose(self, hits, allowed, wait, aim_u, cache, dx):
        S = self.S
        d_seg = np.full(S, np.inf)
        for s in range(S):
            if allowed[s] and hits[s][0]:
                d_seg[s] = math.hypot(hits[s][2][1] - self.pos[s, 1], hits[s][2][2] - self.pos[s, 2])
        types = sorted({int(self.seg_type[s]) for s in range(S) if allowed[s]})
        rep = [min((s for s in range(S) if self.seg_type[s] == k and allowed[s]), key=lambda s: self.tempo[s]) for k in types]
        dists = [d_seg[r_] for r_ in rep]
        i = int(np.argmin(dists))  # torch's min: the first of equal values
        dist, typ = dists[i], types[i]
        swing, best_tempo, fastest, fast_tempo = 0, np.inf, 0, -np.inf
        for s in range(S):
            if not allowed[s] or self.seg_type[s] != typ:
                continue
            fits = hits[s][0] and hits[s][1] - wait >= self.lead[s] + self.cfg.policy_dt - 1e-6
            if fits and self.tempo[s] < best_tempo:
                swing, best_tempo = s, self.tempo[s]
            if hits[s][0] and self.tempo[s] > fast_tempo:
                fastest, fast_tempo = s, self.tempo[s]
        late = not np.isfinite(best_tempo)
        if late:
            swing = fastest
        key = (swing, round(dx, 6))
        if key not in cache:
            cache[key] = self._target(swing, hits[swing], aim_u)
        tg = cache[key]
        return dict(swing=swing, type=typ, late=late, t_strike=hits[swing][1], p_ball=hits[swing][2], v_ball=hits[swing][3],
                    w_ball=hits[swing][4], offset_yz=dist, **{**tg, "valid": bool(np.isfinite(dist) and tg["valid"])})

    def plan_one(self, traj, spin, t0, dx, roles=(0, 1), types=None, t_ready=None, aim_u=None, cache=None):
        """HitterPlanner.plan for one ball whose predicted flight is (traj, spin), the hitting planes moved by dx."""
        hits = [crossing(traj, spin, self.pos[s, 0] + dx) for s in range(self.S)]
        tm = np.ones(self.S, bool) if types is None else np.isin(self.seg_type, list(types))
        tm &= ~self.excl
        groups = [m for r_, m in ((0, ~self.fb & tm), (1, self.fb & tm)) if r_ in roles and m.any()]
        wait = 0.0 if t_ready is None else t_ready - (0.0 if t0 is None else t0)
        cache = {} if cache is None else cache
        out = self._choose(hits, groups[0], wait, aim_u, cache, dx)
        for fb in groups[1:]:
            if not out["valid"]:
                alt = self._choose(hits, fb, wait, aim_u, cache, dx)
                if alt["valid"]:
                    out = alt
        out["t_strike"] = out["t_strike"] + (0.0 if t0 is None else t0)
        return out

    # ---- the footwork search (eval_closed_loop.py plan_at) -------------------------------------------------------------
    def plan_at(self, p, v, w, t0, k_av, dt, aim_u, prior_bounces=0, t_ready=None):
        """Swing, strike, racket target and step (forward, left) for one ball state (p, v, w) at t0 (None = at the launch),
        the plan being available k_av policy steps after the launch. Returns (plan, step)."""
        traj, spin = predict_traj(np.asarray(p, float), np.asarray(v, float), np.asarray(w, float), int(prior_bounces),
                                  self.cfg.horizon, self.C, self.caps)
        cache = {}
        plan, chosen, step = None, False, np.zeros(2)
        for margin, allow_late in self.conds:
            rnd = (self.late_first if allow_late and self.avoid_late else []) + self.passes
            for (roles, types), dx in [(r_, dx) for r_ in rnd for dx in self.dx_grid]:
                if abs(dx) > self.fw[0] + 1e-9 or (types is not None and chosen):
                    continue
                pdx, ok = None, False
                for pk in ([self.plan_one(traj, spin, t0, dx, roles, types, t_ready, aim_u, cache)] if not isinstance(types, list)
                           else [self.plan_one(traj, spin, t0, dx, roles, (k,), t_ready, aim_u, cache) for k in types]):
                    dd = pk["p_face"] - self.pos[pk["swing"]]
                    dd[0] -= dx
                    s_ = pk["swing"]
                    ok_k = (pk["valid"] and self.lo + margin <= dd[2] <= self.hi - margin and abs(dd[1]) <= self.lat + self.fw[1] - margin
                            and abs(dx) <= self.fwx[s_] + 1e-9 and abs(dd[1]) <= self.lat + self.fwy[s_] - margin)
                    if not allow_late:
                        K = round(pk["t_strike"] / dt) if np.isfinite(pk["t_strike"]) else 0
                        ok_k = ok_k and not (K - k_av - 1 - self.strike_idx[pk["swing"]] < 0)
                    if pdx is None:
                        pdx, ok = pk, ok_k
                        continue
                    if ok_k and (not ok or pk["offset_yz"] < pdx["offset_yz"]):
                        pdx = pk
                    ok = ok or ok_k
                take = (ok and not chosen) if plan is not None else True
                if take:
                    plan = dict(pdx)
                    step[0] = dx
                chosen = chosen or ok
        off = (plan["p_face"] - self.pos[plan["swing"]])[1]
        lim = self.fwy[plan["swing"]]
        step[1] = float(np.clip(np.sign(off) * max(abs(off) - self.lat_comfort, 0.0), -lim, lim))
        return plan, step

    def derive(self, plan, step, k_av, dt):
        """In the reach box at its step; steps from the launch to the strike; the ready hold once the plan is there."""
        d = plan["p_face"] - self.pos[plan["swing"]] - np.array([step[0], step[1], 0.0])
        reach = bool(plan["valid"] and abs(d[1]) <= self.lat and self.lo <= d[2] <= self.hi)
        K = int(np.round(plan["t_strike"] / dt)) if np.isfinite(plan["t_strike"]) else 0
        return reach, K, K - k_av - 1 - int(self.strike_idx[plan["swing"]])

    def plan_fixed(self, p, v, w, t0, plane_x, swing, goal, ft_pref, prior_bounces=0):
        """HitterPlanner.plan_fixed: a re-plan for a chosen swing, its plane x and the first plan's aim."""
        traj, spin = predict_traj(np.asarray(p, float), np.asarray(v, float), np.asarray(w, float), int(prior_bounces),
                                  self.cfg.horizon, self.C, self.caps)
        hit = crossing(traj, spin, plane_x)
        tg = self._target(swing, hit, None, goal=goal, ft_pref=ft_pref)
        return dict(swing=swing, t_strike=hit[1] + (0.0 if t0 is None else t0), p_ball=hit[2], v_ball=hit[3], w_ball=hit[4],
                    **{**tg, "valid": bool(hit[0] and tg["valid"])})
