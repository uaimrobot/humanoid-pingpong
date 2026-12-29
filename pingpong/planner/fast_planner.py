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
# FastPlanner(fitted_bounce=True) (RuntimeConfig.fitted_bounce, 2026-12-27): the incoming ball's bounce on our half as the real balls
# of the 2026-12-23 robot runs show it, in place of BallSim's: the table's restitution and friction, and the factor on the spin's
# effect on the flight AFTER that bounce (C[16]; 1 = BallSim's). The spin itself is kept: the paddle hit is still planned with it.
# Fitted to the ball's position at the plans' strike times (4 runs, 152 normal throws; fitted on one policy's runs, tested on the
# other's, both ways the same values); see RuntimeConfig.fitted_bounce for the tests
FITTED_BOUNCE = {"restitution": 0.92, "friction": 0.15, "spin_effect_after_bounce": 0.0}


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
def _shoot_speed(p0, w, goal, t, iters, kd, km, g):
    """|shoot(p0, w, goal, t, ...)| without allocations (the same 2 ms RK2 midpoint flight, the same fixed point): the ball speed off
    the racket for a flight time t (2026-12-12, speed requests)."""
    wx, wy, wz = w[0], w[1], w[2]
    vx0 = (goal[0] - p0[0]) / t
    vy0 = (goal[1] - p0[1]) / t
    vz0 = (goal[2] - p0[2]) / t + 0.5 * g * t
    n = int(math.ceil(t / H))
    for _ in range(iters):
        px, py, pz, vx, vy, vz = p0[0], p0[1], p0[2], vx0, vy0, vz0
        for i in range(n):
            h = min(max(t - i * H, 0.0), H)
            s = math.sqrt(vx * vx + vy * vy + vz * vz)
            ax = -kd * s * vx + km * (wy * vz - wz * vy)
            ay = -kd * s * vy + km * (wz * vx - wx * vz)
            az = -kd * s * vz + km * (wx * vy - wy * vx) - g
            mx, my, mz = vx + 0.5 * h * ax, vy + 0.5 * h * ay, vz + 0.5 * h * az
            s = math.sqrt(mx * mx + my * my + mz * mz)
            nx = vx + h * (-kd * s * mx + km * (wy * mz - wz * my))
            ny = vy + h * (-kd * s * my + km * (wz * mx - wx * mz))
            nz = vz + h * (-kd * s * mz + km * (wx * my - wy * mx) - g)
            px, py, pz = px + h * 0.5 * (vx + nx), py + h * 0.5 * (vy + ny), pz + h * 0.5 * (vz + nz)
            vx, vy, vz = nx, ny, nz
        vx0 += (goal[0] - px) / t
        vy0 += (goal[1] - py) / t
        vz0 += (goal[2] - pz) / t
    return math.sqrt(vx0 * vx0 + vy0 * vy0 + vz0 * vz0)


@njit(cache=True, nogil=True)
def _shoot_vel(p0, w, goal, t, iters, kd, km, g):
    """shoot(p0, w, goal, t, ...) without allocations (2026-12-13, the speed requests' net search): the same arithmetic in the same
    order, so the same velocity to the last bit (tests/deploy/test_aim_plan.py checks it); ~6x faster."""
    wx, wy, wz = w[0], w[1], w[2]
    vx0 = (goal[0] - p0[0]) / t
    vy0 = (goal[1] - p0[1]) / t
    vz0 = (goal[2] - p0[2]) / t + 0.5 * g * t
    n = int(math.ceil(t / H))
    for _ in range(iters):
        px, py, pz, vx, vy, vz = p0[0], p0[1], p0[2], vx0, vy0, vz0
        for i in range(n):
            h = min(max(t - i * H, 0.0), H)
            s = math.sqrt(vx * vx + vy * vy + vz * vz)
            ax = -kd * s * vx + km * (wy * vz - wz * vy)
            ay = -kd * s * vy + km * (wz * vx - wx * vz)
            az = -kd * s * vz + km * (wx * vy - wy * vx) - g
            mx, my, mz = vx + 0.5 * h * ax, vy + 0.5 * h * ay, vz + 0.5 * h * az
            s = math.sqrt(mx * mx + my * my + mz * mz)
            nx = vx + h * (-kd * s * mx + km * (wy * mz - wz * my))
            ny = vy + h * (-kd * s * my + km * (wz * mx - wx * mz))
            nz = vz + h * (-kd * s * mz + km * (wx * my - wy * mx) - g)
            px, py, pz = px + h * 0.5 * (vx + nx), py + h * 0.5 * (vy + ny), pz + h * 0.5 * (vz + nz)
            vx, vy, vz = nx, ny, nz
        vx0 += (goal[0] - px) / t
        vy0 += (goal[1] - py) / t
        vz0 += (goal[2] - pz) / t
    return vx0, vy0, vz0


@njit(cache=True, nogil=True)
def _net_z(p0, vx, vy, vz, w, x_net, kd, km, g):
    """net_clear(...)[0] without allocations (2026-12-13): the ball centre's height where the flight crosses the net plane (-inf:
    never), the same arithmetic in the same order."""
    wx, wy, wz = w[0], w[1], w[2]
    px, py, pz = p0[0], p0[1], p0[2]
    h = H
    for _ in range(int(1.5 / H)):
        s = math.sqrt(vx * vx + vy * vy + vz * vz)
        ax = -kd * s * vx + km * (wy * vz - wz * vy)
        ay = -kd * s * vy + km * (wz * vx - wx * vz)
        az = -kd * s * vz + km * (wx * vy - wy * vx) - g
        mx, my, mz = vx + 0.5 * h * ax, vy + 0.5 * h * ay, vz + 0.5 * h * az
        s = math.sqrt(mx * mx + my * my + mz * mz)
        nx = vx + h * (-kd * s * mx + km * (wy * mz - wz * my))
        ny = vy + h * (-kd * s * my + km * (wz * mx - wx * mz))
        nz = vz + h * (-kd * s * mz + km * (wx * my - wy * mx) - g)
        qx, qy, qz = px + h * 0.5 * (vx + nx), py + h * 0.5 * (vy + ny), pz + h * 0.5 * (vz + nz)
        if px < x_net and qx >= x_net:
            a = (x_net - px) / max(qx - px, 1e-9)
            return pz + a * (qz - pz)
        px, py, pz, vx, vy, vz = qx, qy, qz, nx, ny, nz
    return -np.inf


@njit(cache=True, nogil=True)
def _clears_net(p0, w, goal, t, iters, kd, km, g, x_net, z_min):
    """The shot to goal in flight time t crosses the net plane at least z_min high (the planner's net check, its margin included).
    2026-12-13: allocation-free (_shoot_vel, _net_z: bit-identical to shoot + net_clear, 5x faster)."""
    vx, vy, vz = _shoot_vel(p0, w, goal, t, iters, kd, km, g)
    return _net_z(p0, vx, vy, vz, w, x_net, kd, km, g) >= z_min


@njit(cache=True, nogil=True)
def _net_margin(p0, w, goal, t, iters, kd, km, g, x_net, z_min):
    """How far above z_min the shot to goal in flight time t crosses the net plane (< 0: it does not clear; -inf: never crosses)."""
    vx, vy, vz = _shoot_vel(p0, w, goal, t, iters, kd, km, g)
    return _net_z(p0, vx, vy, vz, w, x_net, kd, km, g) - z_min


@njit(cache=True, nogil=True)
def _net_time(p0, w, goal, a, b, za, zb, iters, kd, km, g, x_net, z_min):
    """The shortest flight time in [a, b] whose shot clears the net (the margin za < 0 at a, zb >= 0 at b; the margin grows with
    the flight time): Illinois regula falsi on the margin, bisecting when it is not finite, until the bracket is 1/8192 of the window
    (the old bisection's resolution) or the clearing side is within 0.02 mm of the net margin. Returns the clearing side (2026-12-13:
    ~5 shots instead of 13, the same flight time within the resolution)."""
    res = (b - a) / 8192.0
    side = 0
    for _ in range(40):
        if b - a <= res or zb <= 2e-5:
            break
        if math.isfinite(za) and math.isfinite(zb):
            m = (a * zb - b * za) / (zb - za)
            m = min(max(m, a + 0.25 * res), b - 0.25 * res)
        else:
            m = 0.5 * (a + b)
        zm = _net_margin(p0, w, goal, m, iters, kd, km, g, x_net, z_min)
        if zm >= 0.0:
            b, zb = m, zm
            if side == 1:
                za *= 0.5
            side = 1
        else:
            a, za = m, zm
            if side == -1:
                zb *= 0.5
            side = -1
    return b


@njit(cache=True, nogil=True)
def speed_flight_time_core(p0, w, goal, speed, lo, hi, iters, kd, km, g, tol, x_net, z_min):
    """The flight time in [lo, hi] whose shot (shoot) to goal clears the net (crosses x_net at least z_min high) and leaves at
    `speed`. Returns (flight time, clamped: no flight time does - the nearest one is returned).
    The speed falls with the flight time up to the slowest shot's (the no-drag formula; with drag the true minimum is ~0.03 s later and
    < 0.03 m/s lower, 2026-12-12) and rises again beyond it (higher arcs); the net clearance only grows with the flight time (every
    one of 2000 logged strikes), so the shots that clear are [tn, hi]. The flatter (direct) side [tn, slowest] is used when it is not
    empty; else (a goal just past the net: only higher arcs clear) the arc side [tn, hi], where the speed rises with the time.
    Illinois regula falsi to a relative speed error tol. None clears at all: the direct side without the net (the planner's
    candidates decide, as without a request)."""
    dx, dy, dz = goal[0] - p0[0], goal[1] - p0[1], goal[2] - p0[2]
    a2 = dx * dx + dy * dy + dz * dz
    tb = min(hi, max(lo, math.sqrt(math.sqrt(4.0 * a2 / (g * g)))))  # the slowest shot's flight time (no drag): the direct side's end
    tn = lo
    if p0[0] < x_net:
        za = _net_margin(p0, w, goal, lo, iters, kd, km, g, x_net, z_min)
        if za < 0.0:
            zb = _net_margin(p0, w, goal, hi, iters, kd, km, g, x_net, z_min)
            if zb >= 0.0:  # the shortest flight time that clears (2026-12-13: Illinois on the net margin, was a 13-step bisection)
                tn = _net_time(p0, w, goal, lo, hi, za, zb, iters, kd, km, g, x_net, z_min)
    if tn > tb:  # only higher arcs clear: [tn, hi], the speed rises with the flight time
        fa = _shoot_speed(p0, w, goal, tn, iters, kd, km, g) - speed
        if fa >= 0.0:  # the request is slower than the slowest arc that clears
            return tn, fa > tol * speed
        fb = _shoot_speed(p0, w, goal, hi, iters, kd, km, g) - speed
        if fb <= 0.0:  # faster than the window's longest arc
            return hi, fb < -tol * speed
        return _illinois_time(p0, w, goal, speed, tn, hi, fa, fb, iters, kd, km, g, tol), False
    fa = _shoot_speed(p0, w, goal, tn, iters, kd, km, g) - speed
    if fa <= 0.0:  # even the shortest flight time that clears is too slow: the request is faster than the window / the net allow
        return tn, fa < -tol * speed
    fb = _shoot_speed(p0, w, goal, tb, iters, kd, km, g) - speed
    if fb >= 0.0:  # even the slowest direct shot is too fast: the request is slower than the window allows
        return tb, fb > tol * speed
    return _illinois_time(p0, w, goal, speed, tn, tb, fa, fb, iters, kd, km, g, tol), False


@njit(cache=True, nogil=True)
def _illinois_time(p0, w, goal, speed, a, b, fa, fb, iters, kd, km, g, tol):
    """The flight time in [a, b] (speed error fa, fb of opposite signs) whose shot leaves at `speed` (Illinois regula falsi)."""
    side = 0
    t = b
    for _ in range(30):
        t = (a * fb - b * fa) / (fb - fa)
        ft = _shoot_speed(p0, w, goal, t, iters, kd, km, g) - speed
        if abs(ft) <= tol * speed:
            break
        if ft * fb > 0.0:
            b, fb = t, ft
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = t, ft
            if side == 1:
                fb *= 0.5
            side = 1
    return t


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
def _km_post(C):
    """The spin's effect on the flight after a bounce on our half: km x C[16] (a C without C[16]: km, as BallSim)."""
    if C.shape[0] > 16:
        return C[1] * C[16]
    return C[1]


@njit(cache=True, nogil=True)
def predict_traj(p, v, w, prior_bounces, horizon, C, caps):
    """BallSim without a paddle or robot, 2 ms steps, as HitterPlanner.predict sees it. Returns per step (n_steps, 15):
    t_before, p_before (3), p_after (3), v_before (3), v_after (3), w_after... packed as [t, p0(3), p1(3), v0(3), v1(3), ok, -]
    and the spin after each step (n_steps, 3). `ok`: a crossing in this step is valid (exactly one bounce on our half so far,
    none in this very step, nothing else touched). Stops at anything but our table half (the rest cannot be valid).
    C: kd, km, g, r, m, inertia, table centre x / y, height, length, width, e, mu, net half thickness + r, panel top, net overhang
    and (optional) the factor on km after a bounce on our half (_km_post)."""
    kd, km, g, r, m, inertia = C[0], C[1], C[2], C[3], C[4], C[5]
    cx, cy, th, tl, tw, te, tmu, dn, ptop, ovh = C[6], C[7], C[8], C[9], C[10], C[11], C[12], C[13], C[14], C[15]
    n = int(horizon / H)
    out = np.zeros((n, 15))
    spin = np.zeros((n, 3))
    near_b = prior_bounces
    kmp = _km_post(C)  # the spin's effect after our bounce: from the start when the ball has bounced already
    kmn = kmp if prior_bounces >= 1 else km
    t = 0.0
    up = np.array([0.0, 0.0, 1.0])
    k = 0
    for k in range(n):
        p1, v1 = _rk2(p, v, w, H, kd, kmn, g)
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
            pn_, vn_ = _rk2(ph, vb, wb, (1.0 - tau) * H, kd, kmp, g)
            wn_ = wb
        else:  # net or floor: the plan is invalid from here on
            out[k, 0], out[k, 1:4], out[k, 4:7], out[k, 7:10], out[k, 10:13], out[k, 13] = t, p, p1, v, v1, 0.0
            spin[k] = w
            return out[:k + 1], spin[:k + 1]
        if ours:
            near_b += 1
            kmn = kmp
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


def contact_basis(n):
    """The in-plane basis of a planned normal n for the contact correction (scripts/checks/contact_learn.py basis): u1 = z x n
    normalized (~ the robot's left for a normal toward the opponent), u2 = n x u1 (~ up)."""
    n = np.asarray(n, float) / max(float(np.linalg.norm(n)), 1e-12)
    u1 = np.cross(np.array([0.0, 0.0, 1.0]), n)
    u1 = u1 / max(float(np.linalg.norm(u1)), 1e-9)
    return u1, np.cross(n, u1)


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
def _cross(a, b):
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


@njit(cache=True, nogil=True)
def spin_axis(p_hit, goal):
    """2026-12-13: the topspin axis of a shot from p_hit toward goal: z x its horizontal direction (+ about it = topspin, the Magnus
    force pushes the ball down; - = backspin)."""
    dx, dy = goal[0] - p_hit[0], goal[1] - p_hit[1]
    h = max(math.sqrt(dx * dx + dy * dy), 1e-9)
    return np.array([-dy / h, dx / h, 0.0])


@njit(cache=True, nogil=True)
def spin_shot(p_hit, v_in, w_in, goal, tt, s, iters, kd, km, g):
    """2026-12-13 (FastPlanner.spin_out): the ball's spin off the racket for a topspin target s [rad/s about spin_axis] and the shot
    to goal in tt that flies with it. An impact changes the spin only perpendicular to the velocity change dv = v_out - v_in
    (racket_spin), so the change is along the axis's part perpendicular to dv, sized so the spin about the axis is s; dv depends on
    the shot, so 3 rounds. Returns (v_out, w_out); v_out non-finite if no shot."""
    a = spin_axis(p_hit, goal)
    w = w_in + (s - _dot(w_in, a)) * a
    v_o = shoot(p_hit, w, goal, tt, iters, kd, km, g)
    for _ in range(3):
        dv = v_o - v_in
        q = math.sqrt(_dot(dv, dv))
        if not (q > 1e-9):
            break
        dv = dv / q
        b = a - _dot(a, dv) * dv
        ba = _dot(b, a)
        if ba < 1e-6:
            break
        w = w_in + ((s - _dot(w_in, a)) / ba) * b
        v_o = shoot(p_hit, w, goal, tt, iters, kd, km, g)
    return v_o, w


@njit(cache=True, nogil=True)
def racket_spin(v_out, w_out, v_in, w_in, e, r):
    """2026-12-13 (FastPlanner.spin_out): the face normal and racket velocity that turn (v_in, w_in) into (v_out, w_out) under the
    simulator's contact (pingpong/ball/ball_physics.py _impact: hollow ball I = 2/3 m r^2, the slip stopped = grip): the impulse
    gives dv = v_out - v_in and dw = -(3 / 2r) n x dv, so n x dv = -(2r/3) dw fixes the normal (dw's part along dv, which no
    impact gives, is dropped); the restitution law gives the racket's normal speed, rolling at the end its tangential velocity.
    With w_out = w_in this is racket(..., match=True). Returns (normal, racket velocity, the spin it gives, grip need = |dv_t| /
    dv.n: the paddle friction must be at least this for the grip)."""
    dv = v_out - v_in
    q = max(_dot(dv, dv), 1e-12)
    c = -(2.0 * r / 3.0) * (w_out - w_in)
    c = c - (_dot(c, dv) / q) * dv
    n_p = _cross(dv, c) / q
    n = n_p + math.sqrt(max(1.0 - _dot(n_p, n_p), 0.0) / q) * dv
    n = n / math.sqrt(_dot(n, n))
    w_real = w_in - (1.5 / r) * c
    v_rn = (_dot(v_out, n) + e * _dot(v_in, n)) / (1.0 + e)
    u = v_out + _cross(w_real, -r * n)
    v_r = v_rn * n + (u - _dot(u, n) * n)
    dn = _dot(dv, n)
    dt_ = dv - dn * n
    return n, v_r, w_real, math.sqrt(_dot(dt_, dt_)) / max(dn, 1e-9)


@njit(cache=True, nogil=True)
def racket_target_core(p_hit, v_in, w_in, goal, cands, push, cap, v_clip, push_ratio, z_top, cy, y_lim, x_net, e, r, match,
                       shoot_iters, kd, km, g, spin_s):
    """The flight-time choice of HitterPlanner.racket_target for one ball. Regular swing (push False): the first candidate (in
    preference order) that clears the net and, with a speed cap (cap > 0), is slow enough; else the slowest that clears.
    Push: of the candidates that clear the net, the racket velocity nearest the clip's (push_ratio > 0: the speed nearest
    push_ratio x the clip's). spin_s (2026-12-13): NaN = the ball keeps its spin (match_tangential, no slip), else the topspin
    [rad/s] the racket gives it (spin_shot / racket_spin). Returns found, v_out, flight time, the spin off the racket."""
    keep = math.isnan(spin_s)
    w_out = w_in  # match_tangential keeps the spin (no slip)
    best_v, best_t, best_w, found = np.zeros(3), np.nan, w_in, False
    slow_v, slow_t, slow_w, slow_s = np.zeros(3), np.nan, w_in, np.inf
    best_cost = np.inf
    for i in range(cands.shape[0]):
        tt = cands[i]
        if keep:
            v_o = shoot(p_hit, w_out, goal, tt, shoot_iters, kd, km, g)
        else:
            v_o, w_out = spin_shot(p_hit, v_in, w_in, goal, tt, spin_s, shoot_iters, kd, km, g)
            if not (np.isfinite(v_o[0]) and np.isfinite(v_o[1]) and np.isfinite(v_o[2])):
                continue
        z_net, y_net = net_clear(p_hit, v_o, w_out, x_net, kd, km, g)
        ok = z_net >= z_top and abs(y_net - cy) <= y_lim
        if not ok:
            continue
        if keep:
            _, v_r = racket(v_o, v_in, w_in, e, r, match)
        else:
            _, v_r, w_out, _ = racket_spin(v_o, w_out, v_in, w_in, e, r)
        if not push:
            s = math.sqrt(_dot(v_r, v_r))
            if cap > 0:
                if s < slow_s:
                    slow_v, slow_t, slow_w, slow_s = v_o, tt, w_out, s
                if s > cap:
                    continue
            return True, v_o, tt, w_out
        cost = abs(math.sqrt(_dot(v_r, v_r)) - push_ratio * math.sqrt(_dot(v_clip, v_clip))) if push_ratio > 0 else math.sqrt(_dot(v_r - v_clip, v_r - v_clip))
        if cost < best_cost:
            best_v, best_t, best_w, best_cost, found = v_o, tt, w_out, cost, True
    if not push and cap > 0 and np.isfinite(slow_s):
        return True, slow_v, slow_t, slow_w
    return found, best_v, best_t, best_w


@njit(cache=True, nogil=True)
def aim_goal_mlp(x, gi, d0, d1, mu, sd, W1, b1, W2, b2, W3, b3, iters, relax, xlo, xhi, ylo, yhi):
    """The learned aim correction (scripts/checks/aim_learn.py): a 2-hidden-layer tanh MLP predicts the landing miss m(x) of a goal;
    the goal g with g + m(x(g)) = d is found by over-relaxed fixed-point iteration from g = d, g <- g + relax (d - m(g) - g),
    clipped to the limits. The miss's slope in the goal is -0.6 .. 0 (median -0.2), so relax 1.3 shrinks the residual >= 2x per
    step; 10 steps (the json's "iterations"): p99 < 0.3 mm, max < 1 cm on 3000 logged first plans (2026-12-07; plain iteration
    needed 16).
    x: the feature vector (its goal entries x[gi], x[gi + 1] are set here)."""
    x = x.copy()
    g0, g1 = d0, d1
    n0, n1 = W1.shape[1], W2.shape[1]
    h1 = np.empty(n0)
    h2 = np.empty(n1)
    for _ in range(iters):
        x[gi] = g0
        x[gi + 1] = g1
        for j in range(n0):
            s = b1[j]
            for i in range(x.shape[0]):
                s += (x[i] - mu[i]) / sd[i] * W1[i, j]
            h1[j] = math.tanh(s)
        for j in range(n1):
            s = b2[j]
            for i in range(n0):
                s += h1[i] * W2[i, j]
            h2[j] = math.tanh(s)
        m0, m1 = b3[0], b3[1]
        for i in range(n1):
            m0 += h2[i] * W3[i, 0]
            m1 += h2[i] * W3[i, 1]
        g0 = min(max(g0 + relax * (d0 - m0 - g0), xlo), xhi)
        g1 = min(max(g1 + relax * (d1 - m1 - g1), ylo), yhi)
    return g0, g1


def grid_goal(u0, u1, nd, nw, T):
    """aim_grid (2026-12-07): the centre (x, y) of tile (i, j) of an nd (deep) x nw (wide) grid on the far half of the table, the tile
    picked by the shot's aim numbers u0 (depth: 0 = next to the net) and u1 (side: 0 = the robot's right, -y). The single definition:
    the planner and the analysis (scripts/checks/aim_accuracy.py --grid) both use it."""
    i = min(int(u0 * nd), nd - 1)
    j = min(int(u1 * nw), nw - 1)
    return T.center_x + (i + 0.5) * (T.length / 2) / nd, T.center_y - T.width / 2 + (j + 0.5) * T.width / nw


def speed_request(aim_u):
    """The ball speed off the racket a shot's aim numbers ask for (aim_u[4], m/s; 2026-12-12, pingpong/deploy/aim_plan.py), or None:
    4 numbers or NaN = the flight time drawn from aim_u[2] as before."""
    if aim_u is None or len(aim_u) < 5:
        return None
    v = float(aim_u[4])
    return v if math.isfinite(v) else None


# ----------------------------------------------------------------------------------------------------------- the planner
class FastPlanner:
    """HitterPlanner + the evaluation's footwork search, for one ball. Options as eval_closed_loop.py's flags."""

    def __init__(self, cfg: PlannerCfg, reach=(0.25, -0.30, 0.10), fw=(0.3, 0.4), dx_grid=None, lat_comfort=0.15,
                 last_types=(), late_types=(), avoid_late=False, box_margin=0.0, nearest_type_only=False, fw_fast=None, fast_tempo=1.0,
                 min_strike_z=0.0, inside_step_pref=0.0, inside_step_fwd_max=None, fwd_step_pref=None, table_clear_pref=None,
                 table_clear_fwd_max=None, aim_correction=None, aim_grid=None, contact_correction=None, aim_late=None,
                 fitted_bounce=False, strike_lead=0.0):
        # strike_lead (2026-12-29, off = 0.0): s the swing's strike will come before the ball's (SwingClock strike_lead, the same
        # value): whether a swing can start on time (the tempo / stroke type choice, _plan_ok, derive) is judged at the plan's
        # t_strike - strike_lead; where the ball is met is not changed. Off: the plans to the bit as before
        # fitted_bounce (2026-12-27, off = False): the incoming ball's bounce on our half as FITTED_BOUNCE (the 12-23 robot runs' real
        # balls): the table's restitution / friction (C[11], C[12]) and no effect of the spin on the flight after that bounce (C[16]),
        # the spin itself kept for the paddle hit. The estimator (self.C) and every prediction of the incoming ball follow; the
        # return's flight (self.kd / km / g) does not. Off: BallSim's bounce, as before (C[16] = 1: the same plans to the bit)
        # aim_late (2026-12-08, off = None): a dict (scripts/checks/aim_late_learn.py's json, "type": "mlp_late"): the aim
        # correction decided again at every re-plan (plan_fixed, plan_replane) made at least "cutoff" s before its strike, from that
        # re-plan's swing, predicted ball at the strike, goal, flight-time preference (aim_u[2]) AND the spin estimate carried to the
        # strike (late_goal; the same fixed point as aim_goal_mlp, toward the goal aim_u asks for, aim_wanted). The pipeline keeps
        # the last re-decided goal for the re-plans after the cutoff. The first plan's goal is still aim_correction's. Why: the
        # first plan is made ~0.76 s before the strike, when the ball's prediction is rough and the spin estimate is close to a fixed
        # guess (|error| p50 36 rad/s vs 4-5 at 0.25-0.35 s); a correction decided 250-350 ms before the strike was estimated at
        # 81.6 vs 74.5 % of the 5 x 5 tiles (held out by run; logs/c3_precision/spin/spin_estimate_allp.txt).
        # contact_correction (2026-12-08, off = None): a dict (scripts/checks/contact_learn.py's json, "type": "contact_mlp"): a small
        # MLP predicts where on the blade the ball will meet it (the in-plane offset ball - face centre at the contact, in the planned
        # normal's basis, contact_basis) from the plan (swing, p_face, v_ball, normal, v_racket); every plan this class hands out
        # (plan_at, plan_fixed, plan_replane) gets its face centre moved by "gain" x that offset (a fixed point over "iterations":
        # the offset the model predicts for the moved face; capped at "max_shift" m; the shift is in plan["contact_shift"]). Why: a
        # rim hit (the ball centre past the blade's edge; 2.4 % of the self-rally contacts with OptiTrack, 3.5 % with the camera,
        # ~1 in 6 of the lost balls, ~12 % of them returned) is the racket's position at the contact, ~8 cm off, not the ball or the
        # timing; the offset is largely predictable from the plan (held out by run R^2 0.75; docs/self_rally_test_analysis.md,
        # "Ways to cut the rim hits"). The plan search itself is unchanged (the shift is applied to the chosen plan).
        # aim_grid (2026-12-07, off = None): (nd, nw): each random-aim goal is the centre of a tile of an nd x nw grid on the far half
        # (grid_goal; the tile from aim_u[0], aim_u[1]) instead of a point of the land_frac / land_y box: a test of aiming at every
        # tile, the outer ones included (the box covers only the inner part of a 5 x 5 grid). An aim correction applies on top.
        # aim_correction (2026-12-07, off = None): a dict (scripts/checks/aim_calibrate.py's json) mapping each swing name (and
        # "_global") to the linear model of where a policy's returns land for a landing goal g: land = M g + c (x, y, table frame).
        # With it, a random-aim goal d (the box below) is replaced by the goal that lands at d on average, g = M^-1 (d - c), kept
        # within "limits" ({"past_net": [lo, hi] m past the net, "y_abs": m}). Why: model_29499's self-rally returns land only
        # 0.74-0.78 x as far from the middle as asked (long goals 9 cm short, right-side goals 11 cm inward) and each stroke pulls its
        # own way (forehand drives 9 cm left); policy-specific, so fitted per checkpoint. Re-plans keep the corrected goal.
        # aim_correction with "type": "mlp" (2026-12-07, scripts/checks/aim_learn.py's json): instead, a small MLP predicts the miss
        # of each ball from the first plan's swing, predicted ball at the strike, goal and flight-time preference (aim_u[2]); the
        # goal g with g + miss(g) = d is taken (aim_goal_mlp, "iterations" over-relaxed by "relax"), within "limits". The per-ball part of the miss is mostly systematic
        # (held-out R^2 0.21 depth / 0.56 side from these inputs), which a per-swing linear model cannot follow.
        # inside_step_pref > 0 (2026-12-06, off by default): a plan whose sideways step TOWARD THE BODY for its swing (a forehand's to
        # the left, a backhand's to the right; beyond lat_comfort) is larger than this [m] is taken only when no stroke type at any
        # forward / back step has a smaller one (the search runs once with the limit, then as before: with no such plan the choice is
        # unchanged). Why: for a short ball the backhand's plane (0.22 m behind the forehand's) is often not crossed validly at dx = 0,
        # so the search took the forehand there with a step of up to 0.55 m toward the body; those return 30-56 % in the self-rally
        # (all checkpoints) while a backhand / push 0.1-0.45 m forward was in reach and on time. Steps AWAY from the body are left
        # alone: capping them too swapped well-returned balls for worse plans (Isaac paired: 97 -> 88 %; docs/self_rally_test_analysis.md, C3)
        # inside_step_fwd_max (2026-12-06, table-safe variant, off = None): the inside-step replacement only when it steps at most this
        # far FORWARD [m]; else the plan is the one without the preference (plans with a small inside step are never touched: the
        # capped search runs only for a plan whose inside step is above inside_step_pref). Why: half the replacements step 0.3-0.45 m
        # forward, and forward steps of 0.3 m touch the solid sim table on 23-57 % of balls (> 0.35 m: ~100 %) and return by leaning
        # on it (live_mujoco table_bodies)
        # fwd_step_pref (2026-12-06, off = None): every plan stepping more than this far forward [m] is taken only when none at a
        # smaller forward step works (table first: the rounds are inside & forward, forward, inside, none)
        # table_clear_pref (2026-12-06, off = None): a plan whose blade (a disc of the paddle's radius at p_face, normal to the planned
        # normal) comes closer than this [m] to the table top (the box of the training's table_clearance penalty: near edge to far edge,
        # 3 cm thick under the top) is replaced by one at least this far away, when one is in reach and on time (a third search, after
        # the inside-step one, sharing its plan cache; a replacement keeps the inside-step limit when the plan met it). Why: training
        # penalises the blade within 5 cm of the table, and the policy holds that margin when the plan asks for less: planned 0 ->
        # 4.2-4.6 cm at the contact, the racket 3-4 cm high, return faults 19-23 % vs 3-4.5 % for plans > 10 cm away; plans < 5 cm
        # are 11-15 % of rally balls and 25-37 % of the return faults (docs/self_rally_test_analysis.md, 'Precision diagnosis')
        # table_clear_fwd_max (None = no limit): the table-clear replacement only up to this forward step [m] (its replacements step
        # forward twice as often; forward steps of 0.3 m touch the solid sim table on 23-57 % of launcher balls)
        # min_strike_z > 0: no strike planned below this height above the floor [m]; the search and the reach check treat a lower
        # strike as out of reach (eval_closed_loop.py --min_strike_z). 2026-12-03: v1 stage 4 keeps clear of the table and misses
        # strikes below its top at its near edge (< 0.70 m: 3 % returned) that the reach box (30 cm below a clip's strike) allows
        self.cfg = c = cfg
        self.zmin = float(min_strike_z)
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
                           b.radius + T.net_half_thickness, T.height + T.net_height - 2 * T.cord_radius, T.net_overhang, 1.0])
        self.strike_lead = float(strike_lead)
        self.fitted_bounce = bool(fitted_bounce)
        if self.fitted_bounce:
            self.C[11], self.C[12] = FITTED_BOUNCE["restitution"], FITTED_BOUNCE["friction"]
            self.C[16] = FITTED_BOUNCE["spin_effect_after_bounce"]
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
        conds = ([(box_margin, not avoid_late)] if box_margin > 0 else []) + [(0.0, not avoid_late)] + ([(0.0, True)] if avoid_late else [])
        self.inside_step_pref = float(inside_step_pref)
        self.inside_step_fwd_max = None if inside_step_fwd_max is None else float(inside_step_fwd_max)
        self.fwd_step_pref = None if fwd_step_pref is None else float(fwd_step_pref)
        if self.inside_step_fwd_max is not None and (self.inside_step_pref <= 0 or self.fwd_step_pref is not None):
            raise ValueError("inside_step_fwd_max needs inside_step_pref > 0 and no fwd_step_pref")
        # (margin, allow_late, the largest step toward the body, the largest forward step); `chosen` carries over, so a later, looser
        # condition is only a fallback
        inf = math.inf
        self.conds_inside = None
        self.table_clear_pref = float(table_clear_pref or 0.0)
        self.table_clear_fwd_max = inf if table_clear_fwd_max is None else float(table_clear_fwd_max)
        self.aim_grid = None if aim_grid is None else (int(aim_grid[0]), int(aim_grid[1]))
        # speed requests (the 5th aim number, 2026-12-12): the flight times searched for them, (lo, hi) s; None = cfg.flight_time_range
        # (the trained ones). Wider PLANS faster balls to the deep tiles (0.3 s: row 4 ~8.6 vs 7.4 m/s), but the speed cap refuses
        # ~half of them and MuJoCo found no gain (7.5 m/s asked: actual p90 7.5 vs 7.3, 5 x 5 66.7 vs 67.7 %); the slow end is the
        # slowest shot's physics and the short tiles' the net. Simulation only (self_rally_mujoco.py --speed_window; docs/deployment.md)
        self.speed_window = None
        # speed requests (2026-12-13, user "try the deeper targets for fast requests"): when no flight time gives the asked speed to
        # the wanted goal, move the goal along the table's length (its side kept) to the nearest depth where one does, within the aim
        # range's depths (cfg.land_frac_range; the corrections were fitted there) - speed_goal. None = off (the speed is clamped and
        # the goal kept, as before); "fast" = deeper for a request faster than the goal allows (the fastest shot is the flattest one
        # clearing the net, faster the deeper it lands); "both" = also nearer for one slower than the slowest arc allows. The plan
        # records the goal it used ("wanted", before any aim correction). Simulation only (self_rally_mujoco.py --speed_depth)
        self.speed_depth = None
        # 2026-12-13: past that nearest depth by this much more [m] (within the range): a goal moved exactly to the edge of what is
        # possible takes the most sensitive shot there is (the flattest that clears the net / the slowest arc) - one-sided MuJoCo:
        # depth sd 41 vs 29 cm at the same depth and speed. 0 = the nearest depth. Simulation only (--speed_depth_slack)
        self.speed_depth_slack = 0.0
        # 2026-12-13: None = the ball leaves with the spin it came with (match_tangential: the racket moves with the ball's surface, no
        # slip - with a rally's incoming spin the returns leave with BACKSPIN, 91 % in MuJoCo); a number = the topspin [rad/s] the
        # racket brushes onto it (0 = no backspin), by the simulator's contact (racket_spin). Simulation only (--spin_out)
        self.spin_out = None
        # 2026-12-14 (stroke library v2, docs/stroke_library_retrain_design.md 3.2): None = spin_out for every plan, as before; a speed
        # [m/s] = spin_out only for plans with a speed request at least this fast, the others keep the incoming spin (spin_out None).
        # Simulation only (self_rally_mujoco.py --spin_out_min_speed)
        self.spin_out_min_speed = None
        # 2026-12-14: None = off; a number F [m] = for a SPEED REQUEST, plan_at takes the plan that meets the ball highest among the
        # stroke types and forward / back steps of its search (forward at most F; each plan passing the search's own test, on time,
        # with the inside-step cap when inside_step_pref is set) when it is at least strike_high_gain [m] above the usual plan's.
        # Why: the fastest ball that clears the net and still lands is set by the strike height (and the spin); the usual plan's
        # strike is level with the net top (p50 0.95 m) while most incoming balls could be met ~8 cm higher (p90 +26 cm), which
        # lifts the deep goal's fastest ball ~0.5 m/s up to the trained racket's limit (~9.5 m/s); forward steps above 0.2 m hit the
        # sim table (logs/c3_precision/speed/height/strike_height_N.txt). Simulation only (self_rally_mujoco.py --strike_high)
        self.strike_high = None
        self.strike_high_gain = 0.03
        self.type_sw = {int(k): np.array([s for s in range(self.S) if self.seg_type[s] == k and not self.excl[s]], np.int64)
                        for k in sorted({int(t) for t in self.seg_type})}
        self.type_sw = {k: v for k, v in self.type_sw.items() if len(v)}
        self.aim_corr = None
        self.aim_mlp = None
        if aim_correction is not None and aim_correction.get("type") == "mlp":
            A = aim_correction
            names = list(A["swings"])
            col = np.array([names.index(str(nm)) if str(nm) in names else -1 for nm in self.names], np.int64)
            Ws = [np.ascontiguousarray(np.asarray(w, float)) for w in A["W"]]
            bs = [np.asarray(x, float) for x in A["b"]]
            if len(Ws) != 3:
                raise ValueError(f"aim_correction mlp: 2 hidden layers expected, got {len(Ws) - 1}")
            lim = A.get("limits", {})
            lo, hi = lim.get("past_net", [0.20, 1.27])
            ya = float(lim.get("y_abs", 0.62))
            nsw = len(names)
            self.aim_mlp = dict(col=col, nsw=nsw, gi=nsw + 6, mu=np.asarray(A["mean"], float), sd=np.asarray(A["std"], float),
                                W=Ws, b=bs, iters=int(A.get("iterations", 10)), relax=float(A.get("relax", 1.3)),
                                lim=(self.T.center_x + float(lo), self.T.center_x + float(hi), self.T.center_y - ya, self.T.center_y + ya))
            if self.aim_mlp["mu"].shape[0] != nsw + 9 or Ws[0].shape[0] != nsw + 9:
                raise ValueError(f"aim_correction mlp: {nsw} swings + 9 features expected, mean has {self.aim_mlp['mu'].shape[0]}")
        elif aim_correction is not None:
            A = aim_correction
            glob = A["_global"]
            Minv = np.zeros((self.S, 2, 2))
            cc = np.zeros((self.S, 2))
            for k, nm in enumerate(self.names):
                e = A.get(str(nm)) or glob
                Minv[k] = np.linalg.inv(np.asarray(e["M"], float))
                cc[k] = np.asarray(e["c"], float)
            lim = A.get("limits", {})
            lo, hi = lim.get("past_net", [0.20, 1.27])
            ya = float(lim.get("y_abs", 0.62))
            self.aim_corr = (Minv, cc, (self.T.center_x + float(lo), self.T.center_x + float(hi)),
                             (self.T.center_y - ya, self.T.center_y + ya))
        self.aim_late = None
        if aim_late is not None:
            A = aim_late
            if A.get("type") != "mlp_late":
                raise ValueError(f"aim_late: a json of type mlp_late expected (scripts/checks/aim_late_learn.py), got {A.get('type')!r}")
            names = list(A["swings"])
            nsw = len(names)
            Ws = [np.ascontiguousarray(np.asarray(w, float)) for w in A["W"]]
            if len(Ws) != 3 or Ws[0].shape[0] != nsw + 12 or len(A["mean"]) != nsw + 12:
                raise ValueError(f"aim_late: 2 hidden layers and {nsw} swings + 12 features expected")
            lim = A.get("limits", {})
            lo, hi = lim.get("past_net", [0.20, 1.27])
            ya = float(lim.get("y_abs", 0.62))
            self.aim_late = dict(col=np.array([names.index(str(nm)) if str(nm) in names else -1 for nm in self.names], np.int64),
                                 nsw=nsw, gi=nsw + 6, mu=np.asarray(A["mean"], float), sd=np.asarray(A["std"], float), W=Ws,
                                 b=[np.asarray(x, float) for x in A["b"]], iters=int(A.get("iterations", 10)),
                                 relax=float(A.get("relax", 1.3)), cutoff=float(A["cutoff"]),
                                 lim=(self.T.center_x + float(lo), self.T.center_x + float(hi), self.T.center_y - ya, self.T.center_y + ya))
        self.contact_mlp = None
        if contact_correction is not None:
            A = contact_correction
            if A.get("type") != "contact_mlp":
                raise ValueError(f"contact_correction: type 'contact_mlp' expected, got {A.get('type')!r}")
            names = list(A["swings"])
            Ws = [np.ascontiguousarray(np.asarray(w, float)) for w in A["W"]]
            nsw = len(names)
            if len(Ws) != 3 or Ws[0].shape[0] != nsw + 12 or len(A["mean"]) != nsw + 12:
                raise ValueError(f"contact_correction: 2 hidden layers and {nsw} swings + 12 features expected")
            self.contact_mlp = dict(col=np.array([names.index(str(nm)) if str(nm) in names else -1 for nm in self.names], np.int64),
                                    nsw=nsw, mu=np.asarray(A["mean"], float), sd=np.asarray(A["std"], float), W=Ws,
                                    b=[np.asarray(x, float) for x in A["b"]], gain=float(A.get("gain", 1.0)),
                                    max_shift=float(A.get("max_shift", 0.06)), iters=int(A.get("iterations", 3)))
        if self.table_clear_pref > 0 and self.fwd_step_pref is not None:
            raise ValueError("table_clear_pref with fwd_step_pref is not supported")
        T = self.T  # the table-top box (hitter_terms.table_box) and the blade radius, for blade_clearance
        self._tbox = (np.array([T.center_x - T.length / 2, T.center_y - T.width / 2, T.height - 0.03]),
                      np.array([T.center_x + T.length / 2, T.center_y + T.width / 2, T.height]))
        self._blade_r = float(max(c.paddle.semi_x, c.paddle.semi_z))
        th = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
        self._ring = np.stack([np.cos(th), np.sin(th)], -1)
        if self.fwd_step_pref is not None:  # one search, table first
            f, sp = self.fwd_step_pref, self.inside_step_pref
            caps = ([(sp, f)] if sp > 0 else []) + [(inf, f)] + ([(sp, inf)] if sp > 0 else []) + [(inf, inf)]
            self.conds = [(m, al, sc, fc) for sc, fc in caps for m, al in conds]
        else:  # the inside-step preference in two stages (plan_at): the search without it, then, only if that plan's step toward the body
            # is above inside_step_pref, the capped search. 2026-12-06: the same plans as one search with the capped conditions first
            # (1500 / 1500 self-rally robot balls, s5_26500; the same by construction for a single condition, the robot's), and faster
            # (plan time p99 18.2 -> 15.9 ms; off 14.9), as the second search runs for the few balls it can change
            self.conds = [(m, al, inf, inf) for m, al in conds]
            if self.inside_step_pref > 0:
                fmax = inf if self.inside_step_fwd_max is None else self.inside_step_fwd_max
                self.conds_inside = [(m, al, self.inside_step_pref, fmax) for m, al in conds]

    def contact_shifted(self, plan):
        """The plan with its face centre moved by the contact correction (contact_correction); the plan itself when that is off or
        the plan has no finite target. The shift lies in the plane of the planned normal."""
        A = self.contact_mlp
        if A is None or plan is None:
            return plan
        n, p0 = np.asarray(plan["normal"], float), np.asarray(plan["p_face"], float)
        if not (np.all(np.isfinite(n)) and np.all(np.isfinite(p0)) and np.all(np.isfinite(plan["v_ball"]))
                and np.all(np.isfinite(plan["v_racket"]))):
            return plan
        u1, u2 = contact_basis(n)
        nsw = A["nsw"]
        x = np.zeros(nsw + 12)
        if A["col"][int(plan["swing"])] >= 0:
            x[A["col"][int(plan["swing"])]] = 1.0
        x[nsw + 3:nsw + 6], x[nsw + 6:nsw + 9], x[nsw + 9:nsw + 12] = plan["v_ball"], n, plan["v_racket"]
        shift = np.zeros(3)
        for _ in range(A["iters"]):
            x[nsw:nsw + 3] = p0 + shift
            h = (x - A["mu"]) / A["sd"]
            for i, (W, b_) in enumerate(zip(A["W"], A["b"])):
                h = h @ W + b_
                if i < len(A["W"]) - 1:
                    h = np.tanh(h)
            shift = A["gain"] * (h[0] * u1 + h[1] * u2)
            s_n = float(np.linalg.norm(shift))
            if s_n > A["max_shift"]:
                shift *= A["max_shift"] / s_n
        return dict(plan, p_face=p0 + shift, contact_shift=shift)

    def aim_goal(self, s, d):
        """The landing goal for swing s that lands at d (x, y) on average (aim_correction), within its limits."""
        Minv, cc, (xlo, xhi), (ylo, yhi) = self.aim_corr
        g = Minv[s] @ (np.asarray(d, float) - cc[s])
        return np.array([min(max(g[0], xlo), xhi), min(max(g[1], ylo), yhi)])

    def aim_goal_learned(self, s, d, p_hit, v_in, ft_u):
        """The landing goal for swing s that lands at d (x, y) by the learned correction (aim_correction type mlp), within its limits:
        the features are the swing (one-hot), the predicted ball at the strike (p_hit, v_in), the goal and aim_u[2]."""
        A = self.aim_mlp
        x = np.zeros(A["nsw"] + 9)
        if A["col"][s] >= 0:
            x[A["col"][s]] = 1.0
        x[A["nsw"]:A["nsw"] + 3] = p_hit
        x[A["nsw"] + 3:A["nsw"] + 6] = v_in
        x[A["nsw"] + 8] = ft_u
        (W1, W2, W3), (b1, b2, b3) = A["W"], A["b"]
        g0, g1 = aim_goal_mlp(x, A["gi"], float(d[0]), float(d[1]), A["mu"], A["sd"], W1, b1, W2, b2, W3, b3, A["iters"], A["relax"], *A["lim"])
        return np.array([g0, g1])

    def aim_wanted(self, aim_u):
        """The random-aim landing goal (x, y) aim_u asks for, before any aim correction (the land_frac / land_y box, or aim_grid's tile)."""
        c, T = self.cfg, self.T
        if self.aim_grid is not None:
            return np.array(grid_goal(aim_u[0], aim_u[1], self.aim_grid[0], self.aim_grid[1], T), float)
        return np.array([T.center_x - T.length / 2 + (c.land_frac_range[0] + (c.land_frac_range[1] - c.land_frac_range[0]) * aim_u[0]) * T.length,
                         T.center_y + c.land_y_range[0] + (c.land_y_range[1] - c.land_y_range[0]) * aim_u[1]])

    def late_goal(self, swing, hit, t0, late):
        """aim_late: the goal (x, y) re-decided at a re-plan of `swing` from its crossing `hit` (valid, t, p, v, w; t after t0), or None
        (off, no valid crossing, or less than the json's "cutoff" left to the strike). late = (aim_u, the job's time after the origin[,
        the committed full plan's flight-time feature, its "ft_u", or None]). Returns (goal, the wanted goal it corrects when speed_depth
        is on and the shot asks a speed, else None, the flight-time feature it used when the shot asks a speed, else None), or None."""
        A = self.aim_late
        if A is None or late is None or not hit[0]:
            return None
        aim_u, t_now = late[0], late[1]
        if hit[1] + (0.0 if t0 is None else t0) - t_now < A["cutoff"] - 1e-9:
            return None
        d = self.aim_wanted(aim_u)
        v_req = speed_request(aim_u)
        ft_u = aim_u[2]
        if v_req is not None:  # a speed request: the goal it uses (speed_depth: moved to where the speed is possible, as _target)
            d, _, ft_r, _ = self.speed_goal(v_req, hit[2], self.spin_flight(hit[2], hit[4], np.array([d[0], d[1], self.land[2]]),
                                                                             self.spin_for(aim_u)), d)
            # the feature: the committed plan's (2026-12-13), as aim_u[2] without a request: re-plans keep that plan's flight time,
            # and ft_r, recomputed from this crossing, differed from it by p50 0.015 / p90 0.15 of the range (a 7 m/s smoke run)
            ft_c = late[2] if len(late) > 2 else None
            ft_u = ft_r if ft_c is None else float(ft_c)
        n = A["nsw"]
        x = np.zeros(n + 12)
        if A["col"][swing] >= 0:
            x[A["col"][swing]] = 1.0
        x[n:n + 3], x[n + 3:n + 6], x[n + 8], x[n + 9:n + 12] = hit[2], hit[3], ft_u, hit[4]
        (W1, W2, W3), (b1, b2, b3) = A["W"], A["b"]
        g0, g1 = aim_goal_mlp(x, A["gi"], float(d[0]), float(d[1]), A["mu"], A["sd"], W1, b1, W2, b2, W3, b3, A["iters"], A["relax"],
                              *A["lim"])
        return (np.array([g0, g1]), (np.array(d, float) if v_req is not None and self.speed_depth is not None else None),
                (float(ft_u) if v_req is not None else None))

    # ---- one plan call (HitterPlanner.plan) at a footwork step dx ----------------------------------------------------
    def _target(self, s, hit, aim_u, goal=None, ft_pref=None):
        """racket_target for swing s at crossing hit = (valid, t, p, v, w)."""
        c, T = self.cfg, self.T
        _, _, p_hit, v_in, w_in = hit
        push = bool(self.push_aim[s]) and goal is None
        extra = {}
        so = self.spin_for(aim_u)  # the spin_out of this plan (spin_out_min_speed)
        if goal is not None:
            ft0 = c.flight_times[0] if (ft_pref is None or not np.isfinite(ft_pref)) else float(ft_pref)
            offs = c.flight_time_offsets if c.random_aim else tuple(f - c.flight_times[0] for f in c.flight_times)
            cands = np.array([max(ft0 + o, 0.25) for o in offs])
            goal = np.asarray(goal, float)
        elif c.random_aim:
            goal = np.array([*self.aim_wanted(aim_u), self.land[2]])
            v_req = speed_request(aim_u)
            if v_req is None:
                ft_u = aim_u[2]
                ft0 = c.flight_time_range[0] + (c.flight_time_range[1] - c.flight_time_range[0]) * ft_u
            else:  # 2026-12-12: the flight time that sends the ball off at the requested speed to the wanted landing
                goal[:2], ft0, ft_u, clamped = self.speed_goal(v_req, p_hit, self.spin_flight(p_hit, w_in, goal, so), goal[:2])
                # 2026-12-13: ft_u = the aim corrections' flight-time feature here (no request: aim_u[2]); logged so a refit sees it
                extra = {"v_req": v_req, "ft_clamped": clamped, "ft_u": float(ft_u)}
                if self.speed_depth is not None:  # 2026-12-13: the wanted goal used (moved or not), before any aim correction
                    extra["wanted"] = goal[:2].copy()
            cands = np.array([max(ft0 + o, 0.25) for o in c.flight_time_offsets])
            if self.aim_mlp is not None:
                goal[:2] = self.aim_goal_learned(s, goal[:2], p_hit, v_in, ft_u)
            elif self.aim_corr is not None:
                goal[:2] = self.aim_goal(s, goal[:2])
        else:
            goal = self.land.copy()
            cands = np.array(c.flight_times, float)
        if push:
            frac = c.push_land_frac_range[0] + (c.push_land_frac_range[1] - c.push_land_frac_range[0]) * aim_u[3] if c.random_aim else c.push_land_frac
            goal = np.array([T.center_x - T.length / 2 + frac * T.length, goal[1], goal[2]])
            cands = np.array(c.push_flight_times, float)
        cap = c.speed_cap * math.sqrt(self.vel[s] @ self.vel[s]) if c.speed_cap > 0 else 0.0
        spin = so is not None
        if spin and c.velocity_mode != "match_tangential":
            raise ValueError(f"FastPlanner.spin_out needs velocity_mode match_tangential (the contact it inverts), not {c.velocity_mode}")
        found, v_o, ft, w_o = racket_target_core(p_hit, v_in, w_in, goal, cands, push, cap, self.vel[s], c.push_speed_ratio, self.z_top,
                                                 T.center_y, self.y_lim, T.center_x, self.e, self.r, c.velocity_mode == "match_tangential",
                                                 c.shoot_iters, self.kd, self.km, self.g, float(so) if spin else np.nan)
        if spin:  # 2026-12-13: the racket brushes the ball to the planned spin (w_out; grip_need: the paddle friction it needs)
            n, v_r, w_o, grip = racket_spin(v_o, w_o, v_in, w_in, self.e, self.r)
            extra = {**extra, "w_out": w_o, "grip_need": float(grip)}
        else:
            n, v_r = racket(v_o, v_in, w_in, self.e, self.r, c.velocity_mode == "match_tangential")
        p_face = p_hit - self.D * n if c.contact_offset else p_hit.copy()
        if "v_req" in extra and found and abs(ft - cands[0]) > 1e-9:  # the requested speed's flight time refused (the speed cap, the net's side)
            extra["ft_refused"] = True
        return dict(valid=found, p_face=p_face, v_racket=v_r, normal=n, v_out=v_o, flight_time=ft, land=goal, **extra)

    def spin_for(self, aim_u):
        """2026-12-14: the spin_out a plan with these aim numbers uses: spin_out, or None when spin_out_min_speed is set and the plan
        asks no speed or a slower one."""
        if self.spin_out is None or self.spin_out_min_speed is None:
            return self.spin_out
        v = speed_request(aim_u)
        return self.spin_out if v is not None and v >= self.spin_out_min_speed - 1e-9 else None

    def spin_flight(self, p_hit, w_in, goal, spin_out="cfg"):
        """2026-12-13: the spin a shot from p_hit toward goal flies with, for the speed search (it needs one before the shot exists):
        w_in (spin_out None: kept), else w_in with its topspin set to spin_out (spin_shot then corrects it by a little). spin_out:
        the plan's (spin_for), default the planner's own."""
        so = self.spin_out if isinstance(spin_out, str) else spin_out
        if so is None:
            return w_in
        a = spin_axis(np.asarray(p_hit, float), np.asarray(goal, float))
        return np.asarray(w_in, float) + (float(so) - float(np.dot(w_in, a))) * a

    SPEED_TOL = 0.002  # speed requests: the flight time's shot within 0.2 % of the asked speed

    def speed_flight_time(self, speed, p_hit, w, goal):
        """2026-12-12: the flight time that sends a ball from p_hit (spin w, kept at the contact) to goal (x, y, z) leaving at `speed`
        m/s, clearing the net (the planner's check, net_margin included), by the planner's own flight model (speed_flight_time_core):
        the flatter shot when one clears, else a higher arc. Searched within speed_window (None: cfg.flight_time_range, the flight
        times the policy was trained on). Returns (flight time, its place in the TRAINED range held to 0-1 = the aim corrections'
        flight-time feature, clamped: no flight time of the window does it, the nearest is used). The candidates after it are the
        usual offsets around it."""
        c = self.cfg
        lo, hi = c.flight_time_range
        wlo, whi = self.speed_window if self.speed_window is not None else (lo, hi)
        t, clamped = speed_flight_time_core(np.asarray(p_hit, float), np.asarray(w, float), np.asarray(goal, float), float(speed),
                                            float(wlo), float(whi), c.shoot_iters, self.kd, self.km, self.g, self.SPEED_TOL,
                                            float(self.T.center_x), float(self.z_top))
        return float(t), min(max((float(t) - lo) / (hi - lo), 0.0), 1.0), bool(clamped)

    SPEED_DEPTH_TOL = 0.003  # speed_depth: the moved goal's depth to 3 mm (or its edge speed within SPEED_TOL of the request)

    def speed_goal(self, speed, p_hit, w, d):
        """2026-12-13: the goal (x, y) a speed request uses and its flight time: speed_flight_time to the wanted goal d; with speed_depth,
        a clamped request moves the goal along x (its y kept) to the nearest depth whose shot leaves at `speed`, within the aim range's
        depths (cfg.land_frac_range): deeper when the asked speed is above the fastest shot to d ("fast" and "both"), nearer when it
        is below the slowest ("both"). The fastest shot (the flattest that clears the net) and the slowest (the minimum-speed arc) both
        grow with the depth; the depth where the edge speed meets the request is found by Illinois regula falsi on it (2026-12-13: was
        an 8-step bisection, ~2x the solves, and it gave up at the range's end when the request was out of the band there on the OTHER
        side, a slow request near the net); at the range's end the request stays clamped there. A moved goal goes speed_depth_slack
        further the same way (held to the range; less, or none, where that leaves the band), off the edge of what is possible.
        Returns (goal (x, y), flight time, its place in the trained range 0-1, clamped)."""
        c, T, zt = self.cfg, self.T, self.land[2]
        d = np.asarray(d, float)
        t, ft_u, clamped = self.speed_flight_time(speed, p_hit, w, np.array([d[0], d[1], zt]))
        if not clamped or self.speed_depth is None:
            return d.copy(), t, ft_u, clamped
        p_hit, w = np.asarray(p_hit, float), np.asarray(w, float)
        sp = lambda x, tt: _shoot_speed(p_hit, w, np.array([x, d[1], zt]), tt, c.shoot_iters, self.kd, self.km, self.g)  # noqa: E731
        s_d = sp(d[0], t)  # clamped: t is the edge of what is possible at d, s_d its speed
        too_fast = s_d < speed
        if not too_fast and self.speed_depth != "both":
            return d.copy(), t, ft_u, clamped
        sgn = 1.0 if too_fast else -1.0
        x_lo, x_hi = (T.center_x - T.length / 2 + f * T.length for f in c.land_frac_range)
        end = x_hi if too_fast else x_lo  # the range's end the goal moves toward
        if (end - d[0]) * sgn <= 0.0:  # already at (or past) it
            return d.copy(), t, ft_u, clamped
        tol = self.SPEED_TOL * speed
        probe = 50.0 if too_fast else 0.5  # asking past any reachable speed returns the edge: the fastest / the slowest shot

        def f(x):  # the edge speed's margin over the request at depth x, + tol (>= 0: possible there, as speed_flight_time decides)
            tt = self.speed_flight_time(probe, p_hit, w, np.array([x, d[1], zt]))[0]
            return sgn * (sp(x, tt) - speed) + tol, tt

        fb, tb = f(end)
        if fb < 0.0:  # not possible within the range either: the range's end, clamped (the edge's flight time)
            lo, hi = c.flight_time_range
            return np.array([end, d[1]]), tb, min(max((tb - lo) / (hi - lo), 0.0), 1.0), True
        a, fa, b = float(d[0]), sgn * (s_d - speed) + tol, float(end)  # a: not possible (fa < 0), b: possible (fb >= 0)
        side = 0
        for _ in range(12):
            if abs(b - a) < self.SPEED_DEPTH_TOL or fb <= 0.1 * tol:
                break
            x = (a * fb - b * fa) / (fb - fa)
            fx, _ = f(x)
            if fx >= 0.0:
                b, fb = x, fx
                if side == 1:
                    fa *= 0.5
                side = 1
            else:
                a, fa = x, fx
                if side == -1:
                    fb *= 0.5
                side = -1
        res = None
        if self.speed_depth_slack > 0.0:  # further off the edge, within the range - while the request stays possible there: the band
            # of speeds narrows toward the net (near it the fastest and the slowest shot nearly meet), so a goal moved nearer can leave
            # it on the other side; then half the slack, a quarter, an eighth, else none
            for k in range(4):
                sl = self.speed_depth_slack / (2 ** k)
                bs = min(b + sl, end) if too_fast else max(b - sl, end)
                r = self.speed_flight_time(speed, p_hit, w, np.array([bs, d[1], zt]))
                if not r[2]:
                    b, res = bs, r
                    break
        if res is None:
            res = self.speed_flight_time(speed, p_hit, w, np.array([b, d[1], zt]))
        return np.array([b, d[1]]), *res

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
        cands = []  # least_turn: the types on_time accepts (index into types)
        if self.cfg.type_choice in ("on_time", "least_turn"):  # HitterPlanner._choose's rule: the nearest type with a swing on time, within the slack
            d0, best = dists[i], np.inf
            for j, k in enumerate(types):
                on = any(allowed[s] and self.seg_type[s] == k and hits[s][0]
                         and hits[s][1] - self.strike_lead - wait >= self.lead[s] + self.cfg.policy_dt - 1e-6 for s in range(S))
                if on and dists[j] <= d0 + self.cfg.on_time_slack + 1e-9:
                    cands.append(j)
                    if dists[j] < best:
                        best, i_on = dists[j], j
            if np.isfinite(best):
                i = i_on
        elif self.cfg.type_choice != "nearest":
            raise ValueError(f"PlannerCfg.type_choice {self.cfg.type_choice!r}: nearest, on_time or least_turn")
        dist, typ = dists[i], types[i]
        swing, best_tempo, fastest, fast_tempo = 0, np.inf, 0, -np.inf
        for s in range(S):
            if not allowed[s] or self.seg_type[s] != typ:
                continue
            fits = hits[s][0] and hits[s][1] - self.strike_lead - wait >= self.lead[s] + self.cfg.policy_dt - 1e-6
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
        if self.cfg.type_choice == "least_turn" and cands and not late and tg["valid"] and np.isfinite(dist):
            swing, typ, dist, tg = self._least_turn(hits, allowed, wait, aim_u, cache, dx, types, dists, cands, swing, typ, dist, tg)
        return dict(swing=swing, type=typ, late=late, t_strike=hits[swing][1], p_ball=hits[swing][2], v_ball=hits[swing][3],
                    w_ball=hits[swing][4], offset_yz=dist, **{**tg, "valid": bool(np.isfinite(dist) and tg["valid"])})

    def _least_turn(self, hits, allowed, wait, aim_u, cache, dx, types, dists, cands, swing, typ, dist, tg):
        """HitterPlanner._least_turn for one ball (PlannerCfg.type_choice "least_turn"): of the types on_time accepts (cands), the
        one whose slowest on-time swing's clip velocity is turned least from the racket of the plan made (tg); capped types last;
        another type only if its crossing is inside least_turn_reach. That swing's own plan replaces tg when it is valid. Returns
        (swing, type, offset, plan)."""
        S = self.S
        u = np.asarray(tg["v_racket"], float)
        sp = math.sqrt(float(u @ u))
        u = u / max(sp, 1e-9)
        best, pick = np.inf, None
        for j in cands:  # types order, the first strict minimum (torch's min)
            k = types[j]
            s_k, t_k = -1, np.inf
            for s in range(S):
                if allowed[s] and self.seg_type[s] == k and hits[s][0] and hits[s][1] - self.strike_lead - wait >= self.lead[s] + self.cfg.policy_dt - 1e-6 \
                        and self.tempo[s] < t_k:
                    s_k, t_k = s, self.tempo[s]
            if s_k < 0:
                continue
            if s_k != swing:  # a type other than on_time's pick: its crossing inside the reach box (PlannerCfg.least_turn_reach)
                lat, lo, hi = self.cfg.least_turn_reach
                dy, dz = hits[s_k][2][1] - self.pos[s_k, 1], hits[s_k][2][2] - self.pos[s_k, 2]
                if not (abs(dy) <= lat and lo <= dz <= hi):
                    continue
            vc = self.vel[s_k]
            nc = math.sqrt(float(vc @ vc))
            sc = math.degrees(math.acos(min(1.0, max(-1.0, float(u @ vc) / max(nc, 1e-9)))))
            if self.cfg.speed_cap > 0 and sp > self.cfg.speed_cap * nc:
                sc += 180.0
            if sc < best:
                best, pick = sc, (j, s_k)
        if pick is None or pick[1] == swing:
            return swing, typ, dist, tg
        j, s1 = pick
        key = (s1, round(dx, 6))
        if key not in cache:
            cache[key] = self._target(s1, hits[s1], aim_u)
        tg1 = cache[key]
        if not tg1["valid"]:
            return swing, typ, dist, tg
        return s1, types[j], dists[j], tg1

    def plan_one(self, traj, spin, t0, dx, roles=(0, 1), types=None, t_ready=None, aim_u=None, cache=None):
        """HitterPlanner.plan for one ball whose predicted flight is (traj, spin), the hitting planes moved by dx."""
        cache = {} if cache is None else cache
        hk = ("hits", round(float(dx), 9))  # 2026-12-22: a step's crossings once per flight (the search asks again per pass)
        hits = cache.get(hk)
        if hits is None:
            hits = cache[hk] = [crossing(traj, spin, self.pos[s, 0] + dx) for s in range(self.S)]
        tm = np.ones(self.S, bool) if types is None else np.isin(self.seg_type, list(types))
        tm &= ~self.excl
        groups = [m for r_, m in ((0, ~self.fb & tm), (1, self.fb & tm)) if r_ in roles and m.any()]
        wait = 0.0 if t_ready is None else t_ready - (0.0 if t0 is None else t0)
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
        if not self.any_valid_crossing(traj):
            # 2026-12-22: no hitting plane the search can use is crossed validly (the ball goes into the net, bounces on the far half,
            # twice on ours...): no plan of it can be valid, and the full search returns its first candidate after trying all of
            # them (on the robot 110-190 ms instead of 5-60, so a refused ball got 3-4 jobs before commit_until). The same plan, now
            plan, dx0, _ = self._search(self.conds, traj, spin, t0, k_av, dt, aim_u, t_ready, cache, first_only=True)
            return self._finish_plan(plan, dx0)
        plan, dx0, _ = self._search(self.conds, traj, spin, t0, k_av, dt, aim_u, t_ready, cache)
        if self.conds_inside is not None and self.inside_step(plan) > self.inside_step_pref + 1e-9:
            plan2, dx2, ok2 = self._search(self.conds_inside, traj, spin, t0, k_av, dt, aim_u, t_ready, cache)
            if ok2:
                plan, dx0 = plan2, dx2
        if self.table_clear_pref > 0 and self.blade_clearance(plan["p_face"], plan["normal"]) < self.table_clear_pref - 1e-9:
            keep_inside = self.conds_inside is not None and self.inside_step(plan) <= self.inside_step_pref + 1e-9
            conds = self.conds_inside if keep_inside else (self.conds_inside or []) + self.conds
            conds = [(m, al, sc, min(fc, self.table_clear_fwd_max)) for m, al, sc, fc in conds]
            plan3, dx3, ok3 = self._search(conds, traj, spin, t0, k_av, dt, aim_u, t_ready, cache, clear_min=self.table_clear_pref)
            if ok3:
                plan, dx0 = plan3, dx3
        if self.strike_high is not None and speed_request(aim_u) is not None and plan is not None and plan["valid"]:
            hi = self._highest_strike(plan, traj, spin, t0, k_av, dt, aim_u, t_ready, cache)
            if hi is not None:
                gain = float(hi[0]["p_ball"][2] - plan["p_ball"][2])
                plan, dx0 = dict(hi[0], strike_gain=gain), hi[1]
        return self._finish_plan(plan, dx0)

    def any_valid_crossing(self, traj):
        """Whether the predicted flight crosses any swing's hitting plane, at any step of the search's grid, validly (as crossing()
        decides: the FIRST crossing of the plane, at a valid step). False: plan_at can find no valid plan."""
        dxs = np.array([dx for dx in self.dx_grid if abs(dx) <= self.fw[0] + 1e-9], float)
        X = np.unique((self.pos[:, 0][:, None] + dxs[None, :]).ravel())
        cut = (traj[None, :, 1] > X[:, None]) & (traj[None, :, 4] <= X[:, None])  # (planes, steps): the step crosses the plane
        has = cut.any(1)
        first = cut.argmax(1)
        return bool((has & (traj[first, 13] > 0.5)).any())

    def _finish_plan(self, plan, dx0):
        """plan_at's last part: the contact correction and the step (forward, left)."""
        plan = self.contact_shifted(plan)
        step = np.array([dx0, 0.0])
        off = (plan["p_face"] - self.pos[plan["swing"]])[1]
        lim = self.fwy[plan["swing"]]
        step[1] = float(np.clip(np.sign(off) * max(abs(off) - self.lat_comfort, 0.0), -lim, lim))
        return plan, step

    def inside_step(self, plan):
        """A plan's sideways step toward the body for its swing [m] (0 for a step away from it), as plan_at sizes the step."""
        s_ = plan["swing"]
        off = (plan["p_face"] - self.pos[s_])[1]
        if -math.copysign(1.0, self.pos[s_, 1]) * off <= 0:
            return 0.0
        return min(max(abs(off) - self.lat_comfort, 0.0), self.fwy[s_])

    def blade_clearance(self, p_face, normal):
        """The planned blade's smallest distance to the table-top box [m], 0 when touching or inside (the blade as a disc of the paddle's
        radius; against the true blade pose this is within 0.1 cm median of hitter_terms.table_clearance's distance)."""
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        u = np.cross(n, (0.0, 0.0, 1.0))
        nu = np.linalg.norm(u)
        u = u / nu if nu > 1e-6 else np.array([1.0, 0.0, 0.0])
        v = np.cross(n, u)
        pts = np.asarray(p_face, float) + self._blade_r * (self._ring[:, :1] * u + self._ring[:, 1:] * v)
        lo, hi = self._tbox
        d = np.linalg.norm(np.maximum(np.maximum(lo - pts, pts - hi), 0.0), axis=1).min()
        dc = np.linalg.norm(np.maximum(np.maximum(lo - np.asarray(p_face, float), np.asarray(p_face, float) - hi), 0.0))
        return float(min(d, dc))

    def _search(self, conds, traj, spin, t0, k_av, dt, aim_u, t_ready, cache, clear_min=0.0, first_only=False):
        """The footwork search over conds (margin, allow_late, inside-step cap, forward-step cap): (plan, forward step, found).
        clear_min > 0: a plan also needs its blade at least this far from the table top (blade_clearance). first_only (2026-12-22):
        stop at the first candidate (what the search returns when no candidate passes; plan_at uses it when none can)."""
        plan, chosen, dx0 = None, False, 0.0
        for margin, allow_late, step_cap, fwd_cap in conds:
            rnd = (self.late_first if allow_late and self.avoid_late else []) + self.passes
            for (roles, types), dx in [(r_, dx) for r_ in rnd for dx in self.dx_grid]:
                if abs(dx) > self.fw[0] + 1e-9 or dx > fwd_cap + 1e-9 or (types is not None and chosen):
                    continue
                pdx, ok = None, False
                for pk in ([self.plan_one(traj, spin, t0, dx, roles, types, t_ready, aim_u, cache)] if not isinstance(types, list)
                           else [self.plan_one(traj, spin, t0, dx, roles, (k,), t_ready, aim_u, cache) for k in types]):
                    ok_k = self._plan_ok(pk, dx, margin, allow_late, step_cap, clear_min, k_av, dt)
                    if pdx is None:
                        pdx, ok = pk, ok_k
                        continue
                    if ok_k and (not ok or pk["offset_yz"] < pdx["offset_yz"]):
                        pdx = pk
                    ok = ok or ok_k
                take = (ok and not chosen) if plan is not None else True
                if take:
                    plan = dict(pdx)
                    dx0 = dx
                chosen = chosen or ok
                if first_only:
                    return plan, dx0, chosen
        return plan, dx0, chosen

    def _plan_ok(self, pk, dx, margin, allow_late, step_cap, clear_min, k_av, dt):
        """_search's test of one plan at the forward step dx: a racket target, in the reach box (with the side step) by margin, at least
        min_strike_z; a step toward the body at most step_cap; the blade at least clear_min from the table top (clear_min > 0); on
        time (the swing can start after the plan is there) unless allow_late."""
        dd = pk["p_face"] - self.pos[pk["swing"]]
        dd[0] -= dx
        s_ = pk["swing"]
        ok_k = (pk["valid"] and self.lo + margin <= dd[2] <= self.hi - margin and abs(dd[1]) <= self.lat + self.fw[1] - margin
                and pk["p_face"][2] >= self.zmin + margin
                and abs(dx) <= self.fwx[s_] + 1e-9 and abs(dd[1]) <= self.lat + self.fwy[s_] - margin)
        if ok_k and step_cap < math.inf and -math.copysign(1.0, self.pos[s_, 1]) * dd[1] > 0:  # a step toward the body
            ok_k = min(max(abs(dd[1]) - self.lat_comfort, 0.0), self.fwy[s_]) <= step_cap + 1e-9  # its size (as plan_at sizes it)
        if ok_k and clear_min > 0:
            ok_k = self.blade_clearance(pk["p_face"], pk["normal"]) >= clear_min - 1e-9
        if not allow_late:
            K = round((pk["t_strike"] - self.strike_lead) / dt) if np.isfinite(pk["t_strike"]) else 0
            ok_k = ok_k and not (K - k_av - 1 - self.strike_idx[pk["swing"]] < 0)
        return ok_k

    def _highest_strike(self, plan, traj, spin, t0, k_av, dt, aim_u, t_ready, cache):
        """2026-12-14 (strike_high): of the plans per stroke type and forward / back step (forward at most strike_high) that pass
        _plan_ok (the search's first margin, on time, the inside-step cap when inside_step_pref is set, the table clearance when
        table_clear_pref is set), the one that meets the ball highest, if at least strike_high_gain above `plan`'s: (plan, dx) or
        None. A type's crossing heights (any of its swings) bound its plan's from above, so the types are planned highest bound
        first and the search stops when no bound is above the best plan found."""
        z_min = float(plan["p_ball"][2]) + self.strike_high_gain
        margin = self.conds[0][0]
        step_cap = self.inside_step_pref if self.inside_step_pref > 0 else math.inf
        zx, cands = {}, []
        for dx in self.dx_grid:
            if abs(dx) > self.fw[0] + 1e-9 or dx > self.strike_high + 1e-9:
                continue
            for k, sws in self.type_sw.items():
                bound = -math.inf
                for s in sws:
                    key = round(float(self.pos[s, 0] + dx), 9)
                    if key not in zx:
                        h = crossing(traj, spin, self.pos[s, 0] + dx)
                        zx[key] = float(h[2][2]) if h[0] else -math.inf
                    bound = max(bound, zx[key])
                if bound >= z_min:
                    cands.append((bound, dx, k))
        cands.sort(key=lambda c: -c[0])  # stable: equal bounds keep the dx grid's order
        best = None
        for bound, dx, k in cands:
            if best is not None and bound <= best[0]["p_ball"][2]:
                break
            pk = self.plan_one(traj, spin, t0, dx, (0, 1), (k,), t_ready, aim_u, cache)
            if pk["p_ball"][2] >= z_min and (best is None or pk["p_ball"][2] > best[0]["p_ball"][2]) \
                    and self._plan_ok(pk, dx, margin, False, step_cap, self.table_clear_pref, k_av, dt):
                best = (pk, dx)
        return best

    def derive(self, plan, step, k_av, dt):
        """In the reach box at its step; steps from the launch to the (clip's: strike_lead before the plan's) strike; the ready hold
        once the plan is there."""
        d = plan["p_face"] - self.pos[plan["swing"]] - np.array([step[0], step[1], 0.0])
        reach = bool(plan["valid"] and abs(d[1]) <= self.lat and self.lo <= d[2] <= self.hi and plan["p_face"][2] >= self.zmin)
        K = int(np.round((plan["t_strike"] - self.strike_lead) / dt)) if np.isfinite(plan["t_strike"]) else 0
        return reach, K, K - k_av - 1 - int(self.strike_idx[plan["swing"]])

    def plan_fixed(self, p, v, w, t0, plane_x, swing, goal, ft_pref, prior_bounces=0, late=None):
        """HitterPlanner.plan_fixed: a re-plan for a chosen swing, its plane x and the first plan's aim (aim_late, late = (aim_u, the
        job's time after the origin): the aim re-decided while the cutoff allows, late_goal; such a plan carries "late_goal")."""
        traj, spin = predict_traj(np.asarray(p, float), np.asarray(v, float), np.asarray(w, float), int(prior_bounces),
                                  self.cfg.horizon, self.C, self.caps)
        hit = crossing(traj, spin, plane_x)
        g, wanted, ftu = self.late_goal(swing, hit, t0, late) or (None, None, None)
        if g is not None:
            goal = np.array([g[0], g[1], goal[2]])
        tg = self._target(swing, hit, None, goal=goal, ft_pref=ft_pref)
        return self.contact_shifted(dict(swing=swing, t_strike=hit[1] + (0.0 if t0 is None else t0), p_ball=hit[2], v_ball=hit[3],
                                         w_ball=hit[4], **({"late_goal": True} if g is not None else {}),
                                         **({"wanted": wanted} if wanted is not None else {}),
                                         **({"ft_u": ftu} if ftu is not None else {}),
                                         **{**tg, "valid": bool(hit[0] and tg["valid"])}))

    def plan_replane(self, p, v, w, t0, plane_x, swing, goal, ft_pref, station, shifts, prior_bounces=0, late=None):
        """plan_fixed at the committed swing's plane moved by each of `shifts` [m] in turn (the station moving with it), for a
        committed plane the ball no longer crosses validly (2026-12-06: a short ball that bounces twice before it). The first shift
        whose crossing is valid, has a racket target and is in the swing's reach box from the moved station (station = the current
        (forward, left) step); its result carries "shift". None if no shift works. late: as plan_fixed."""
        traj, spin = predict_traj(np.asarray(p, float), np.asarray(v, float), np.asarray(w, float), int(prior_bounces),
                                  self.cfg.horizon, self.C, self.caps)
        for s in shifts:
            hit = crossing(traj, spin, plane_x + s)
            if not hit[0]:
                continue
            g, wanted, ftu = self.late_goal(swing, hit, t0, late) or (None, None, None)
            tg = self._target(swing, hit, None, goal=goal if g is None else np.array([g[0], g[1], goal[2]]), ft_pref=ft_pref)
            if not tg["valid"]:
                continue
            d = np.asarray(tg["p_face"], float) - self.pos[swing] - np.array([station[0] + s, 0.0, 0.0])
            if not (self.lo <= d[2] <= self.hi and abs(d[1]) <= self.lat + self.fwy[swing] and tg["p_face"][2] >= self.zmin):
                continue
            return self.contact_shifted(dict(swing=swing, t_strike=hit[1] + (0.0 if t0 is None else t0), p_ball=hit[2], v_ball=hit[3],
                                             w_ball=hit[4], shift=float(s), **({"late_goal": True} if g is not None else {}),
                                             **({"wanted": wanted} if wanted is not None else {}),
                                             **({"ft_u": ftu} if ftu is not None else {}),
                                             **{**tg, "valid": True}))
        return None
